/// The HHL circuit of simulate.py, written gate by gate for the Microsoft QDK.
///
/// The matrix is given as one-sparse terms of the dilation H = [0 A; A' 0]. Entry i of a
/// term's table holds, lowest bit first, the partner of index i, the sign of the matrix
/// entry, and the size of the phase it contributes in units of 2 pi / 2^g, where g is the
/// size of the phase-gradient register. The same operations are simulated (counting =
/// false) and counted (counting = true). When counting, loops of equal cost run once and
/// are multiplied by QDK.
import Std.Arithmetic.*;
import Std.Arrays.*;
import Std.Convert.*;
import Std.Diagnostics.*;
import Std.Math.*;
import Std.ResourceEstimation.*;
import Std.StatePreparation.*;
import Std.TableLookup.*;

/// Quantum Fourier transform, lowest bit first.
operation Fourier(qs : Qubit[]) : Unit is Adj {
    let t = Length(qs);
    for q in t - 1..-1..0 {
        H(qs[q]);
        for l in 0..q - 1 {
            Controlled R1([qs[l]], (PI() / IntAsDouble(2^(q - l)), qs[q]));
        }
    }
    for q in 0..t / 2 - 1 {
        SWAP(qs[q], qs[t - 1 - q]);
    }
}

/// Sine window: amplitude sqrt(2/M) sin(pi (k + 1/2) / M).
operation Window(clock : Qubit[]) : Unit is Adj {
    let M = IntAsDouble(2^Length(clock));
    X(clock[0]);
    H(clock[0]);
    R1(PI() / M, clock[0]);
    Fourier(clock);
    for q in 0..Length(clock) - 1 {
        R1(-PI() * IntAsDouble(2^q) / M, clock[q]);
    }
}

/// Eigenstate of addition: adding a multiplies the state by exp(2 pi i a / 2^g).
operation PhaseGradient(gradient : Qubit[]) : Unit is Adj {
    let g = Length(gradient);
    for q in 0..g - 1 {
        H(gradient[q]);
        R1(-2.0 * PI() * IntAsDouble(2^q) / IntAsDouble(2^g), gradient[q]);
    }
}

/// Phase exp(+-2 pi i value / 2^g) if control is 1; the sign is minus if negative is 1.
operation AddPhase(control : Qubit, negative : Qubit, value : Qubit[], gradient : Qubit[]) : Unit {
    use masked = Qubit[Length(value)];
    within {
        for q in 0..Length(value) - 1 {
            AND(control, value[q], masked[q]);
        }
        ApplyToEachA(CNOT(negative, _), gradient);
    } apply {
        RippleCarryCGIncByLE(masked, gradient);
    }
}

/// exp(+-i angle H_term), controlled on one clock qubit.
operation Exponential(table : Bool[][], inverse : Bool, control : Qubit, index : Qubit[], gradient : Qubit[]) : Unit {
    let n = Length(index);
    use data = Qubit[Length(table[0])];
    use upper = Qubit();
    let partner = data[0..n - 1];
    let sign = data[n];
    within {
        Select(table, index, data);
    } apply {
        within {
            // Order the pair (index, partner); upper records which one we were on.
            ApplyIfGreaterLE(X, index, partner, upper);
            for q in 0..n - 1 {
                Controlled SWAP([upper], (index[q], partner[q]));
            }
            H(upper);
            CNOT(upper, sign);
            if inverse {
                X(sign);
            }
        } apply {
            AddPhase(control, sign, data[n + 1...], gradient);
        }
    }
}

/// Repeats work: a real loop when simulating, one weighted pass when counting.
operation Times(count : Int, counting : Bool, work : Unit => Unit) : Unit {
    if counting {
        within { RepeatEstimates(count); } apply { work(); }
    } else {
        for _ in 1..count { work(); }
    }
}

/// Second-order product formula, with the half terms of neighbouring steps merged.
operation Evolve(
    half : Bool[][][], full : Bool[][][], inverse : Bool, counting : Bool,
    steps : Int, control : Qubit, index : Qubit[], gradient : Qubit[]
) : Unit {
    let L = Length(half);
    Exponential(half[0], inverse, control, index, gradient);
    let step = () => {
        for j in 1..L - 2 { Exponential(half[j], inverse, control, index, gradient); }
        Exponential(full[L - 1], inverse, control, index, gradient);
        for j in L - 2..-1..1 { Exponential(half[j], inverse, control, index, gradient); }
    };
    Times(steps - 1, counting, () => {
        step();
        Exponential(full[0], inverse, control, index, gradient);
    });
    step();
    Exponential(half[0], inverse, control, index, gradient);
}

/// Clock qubit j controls U^(2^j).
operation Powers(
    half : Bool[][][], full : Bool[][][], inverse : Bool, counting : Bool,
    steps : Int, clock : Qubit[], index : Qubit[], gradient : Qubit[]
) : Unit {
    let t = Length(clock);
    for j in 0..t - 1 {
        if not counting {
            Evolve(half, full, inverse, false, steps * 2^j, clock[j], index, gradient);
        }
    }
    if counting {
        // All clock qubits together use U 2^t - 1 times.
        Evolve(half, full, inverse, true, steps * (2^t - 1), clock[0], index, gradient);
    }
}

/// One use of HHL: clock window, phase estimation, 1/lambda rotation, uncomputation.
/// angles[k] holds the bits of the rotation angle for clock value k, in units of 4 pi / 2^bits.
operation Invert(
    half : Bool[][][], full : Bool[][][], angles : Bool[][], inverse : Bool, counting : Bool,
    steps : Int, clock : Qubit[], index : Qubit[], gradient : Qubit[], flag : Qubit
) : Unit {
    Window(clock);
    Powers(half, full, false, counting, steps, clock, index, gradient);
    Adjoint Fourier(clock);
    let bits = Length(angles[0]);
    use angle = Qubit[bits];
    within {
        Select(angles, clock, angle);
    } apply {
        for q in 0..bits - 1 {
            let size = 4.0 * PI() * IntAsDouble(2^q) / IntAsDouble(2^bits);
            Controlled Ry([angle[q]], (inverse ? -size | size, flag));
        }
    }
    Fourier(clock);
    Powers(half, full, true, counting, steps, clock, index, gradient);
    Adjoint Window(clock);
}

operation Prepare(b : Double[], index : Qubit[]) : Unit is Adj {
    if Length(b) > 0 {
        PreparePureStateD(b, Reversed(index));
    }
}

/// HHL with rounds of amplitude amplification, on registers that start at zero.
/// An empty b leaves state preparation out.
operation Amplified(
    half : Bool[][][], full : Bool[][][], angles : Bool[][], b : Double[], counting : Bool,
    steps : Int, rounds : Int, clock : Qubit[], index : Qubit[], gradient : Qubit[], flag : Qubit
) : Unit {
    PhaseGradient(gradient);
    Prepare(b, index);
    Invert(half, full, angles, false, counting, steps, clock, index, gradient, flag);
    if rounds > 0 {
        Times(rounds, counting, () => {
            // Reflect about the good outcome: flag 1 and clock 0.
            within { ApplyToEachA(X, clock); } apply { Controlled Z(clock, flag); }
            // Every step of Invert is its own mirror image, so its inverse differs only in the rotation.
            Invert(half, full, angles, true, counting, steps, clock, index, gradient, flag);
            Adjoint Prepare(b, index);
            within { ApplyToEachA(X, clock + index + [flag]); } apply { Controlled Z(clock + index, flag); }
            Prepare(b, index);
            Invert(half, full, angles, false, counting, steps, clock, index, gradient, flag);
        });
    }
    Adjoint PhaseGradient(gradient);
}

operation Count(
    half : Bool[][][], full : Bool[][][], angles : Bool[][],
    t : Int, n : Int, g : Int, steps : Int, rounds : Int
) : Unit {
    use (clock, index, gradient, flag) = (Qubit[t], Qubit[n], Qubit[g], Qubit());
    Amplified(half, full, angles, [], true, steps, rounds, clock, index, gradient, flag);
}

/// Runs the circuit and dumps the state. Qubits: clock, index, flag, gradient, each lowest bit first.
operation Simulate(
    half : Bool[][][], full : Bool[][][], angles : Bool[][], b : Double[],
    t : Int, n : Int, g : Int, steps : Int, rounds : Int
) : Unit {
    use (clock, index, flag) = (Qubit[t], Qubit[n], Qubit());
    use gradient = Qubit[g];
    Amplified(half, full, angles, b, false, steps, rounds, clock, index, gradient, flag);
    DumpMachine();
    ResetAll(clock + index + gradient + [flag]);
}
