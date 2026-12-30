//! Exact rational weighted tree sum and resistance via certified CRT.
//! Compare the determinant with independent spanning-tree enumeration,
//! and a grounded Laplacian solve with a principal-cofactor ratio.
use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, PrimeField},
    modular_reconstruction::{
        ModularIntegerDeterminantLimits, ModularRationalRectangularSystem,
        ModularRectangularSolveLimits, determinant_modular_rational_matrix,
        materialize_modular_rational_determinant,
        materialize_modular_rational_rectangular_solution,
        solve_modular_rational_rectangular_system, verify_modular_rational_determinant,
    },
};

const EDGES: [(usize, usize, i128, i128); 6] = [
    (0, 1, 1, 2),
    (0, 2, 2, 3),
    (1, 2, 3, 5),
    (1, 3, 7, 11),
    (2, 3, 5, 7),
    (0, 3, 1, 13),
];

fn run() {
    let budget = &mut BigIntBudget::new(BigIntLimits::default());
    let fields = [2, 3, 5, 7, 11, 101, 103, 65537, 18446744073709551557]
        .map(|p| PrimeField::new(p).unwrap());
    let weights: Vec<_> = EDGES
        .iter()
        .map(|&(_, _, n, d)| BigRational::from_i128(n, d, budget).unwrap())
        .collect();
    // Vertex 3 is ground; remove its row and column.
    let mut laplacian: Vec<_> = (0..9).map(|_| BigRational::zero(budget).unwrap()).collect();
    for (&(u, v, _, _), w) in EDGES.iter().zip(&weights) {
        for i in [u, v] {
            if i < 3 {
                laplacian[i * 3 + i] = laplacian[i * 3 + i].checked_add(w, budget).unwrap();
            }
        }
        if u < 3 && v < 3 {
            for i in [u * 3 + v, v * 3 + u] {
                laplacian[i] = laplacian[i].checked_sub(w, budget).unwrap();
            }
        }
    }
    let determinant = |n, matrix: &[_], budget: &mut BigIntBudget| {
        let limits = ModularIntegerDeterminantLimits::default();
        let r = determinant_modular_rational_matrix(n, matrix, &fields, limits, budget).unwrap();
        verify_modular_rational_determinant(n, matrix, &r, limits, budget).unwrap();
        materialize_modular_rational_determinant(&r, Limits::default(), budget)
            .unwrap()
            .determinant
    };
    let tau = determinant(3, &laplacian, budget);
    let mut direct = BigRational::zero(budget).unwrap();
    // Independent Kirchhoff check: every connected 3-edge subset of a
    // four-vertex graph is a spanning tree. Sum its conductance products.
    let mut count = 0;
    for i in 0..EDGES.len() {
        for j in i + 1..EDGES.len() {
            for k in j + 1..EDGES.len() {
                let mut connected = [0, 1, 2, 3];
                for e in [i, j, k] {
                    let (u, v, _, _) = EDGES[e];
                    let from = connected[v];
                    let to = connected[u];
                    for member in &mut connected {
                        if *member == from {
                            *member = to;
                        }
                    }
                }
                if connected.iter().all(|&x| x == connected[0]) {
                    let w = weights[i]
                        .checked_mul(&weights[j], budget)
                        .unwrap()
                        .checked_mul(&weights[k], budget)
                        .unwrap();
                    direct = direct.checked_add(&w, budget).unwrap();
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 16);
    assert_eq!(tau, direct);
    assert_eq!(tau, BigRational::from_i128(64951, 30030, budget).unwrap());
    // Send unit current into vertex 0 and out of ground. The grounded
    // voltage at vertex 0 is the effective resistance R_03.
    let rhs = [
        BigRational::from_i128(1, 1, budget).unwrap(),
        BigRational::zero(budget).unwrap(),
        BigRational::zero(budget).unwrap(),
    ];
    let system = ModularRationalRectangularSystem {
        rows: 3,
        columns: 3,
        coefficient: &laplacian,
        rhs_columns: 1,
        rhs: &rhs,
    };
    let solved = solve_modular_rational_rectangular_system(
        system,
        &fields,
        ModularRectangularSolveLimits::default(),
        budget,
    )
    .unwrap();
    let affine = materialize_modular_rational_rectangular_solution(
        system,
        &solved,
        Limits::default(),
        budget,
    )
    .unwrap()
    .affine;
    assert_eq!(affine.kernel_columns, 0);
    let potential = affine.particular_numerators[0].as_ref().unwrap();
    let resistance = BigRational::from_ratio(&potential[0], &affine.denominator, budget).unwrap();
    // Cofactor is the 1,2 principal minor, independently certified.
    let minor: Vec<_> = [4, 5, 7, 8]
        .into_iter()
        .map(|i| laplacian[i].checked_clone(budget).unwrap())
        .collect();
    let cofactor = determinant(2, &minor, budget);
    assert_eq!(resistance, cofactor.checked_div(&tau, budget).unwrap());
    assert_eq!(
        resistance,
        BigRational::from_i128(92482, 64951, budget).unwrap()
    );
    let (tn, td) = tau.to_decimal_parts(budget).unwrap();
    let (rn, rd) = resistance.to_decimal_parts(budget).unwrap();
    println!("{count} weighted spanning trees: {tn}/{td}");
    println!("Effective resistance R_03: {rn}/{rd}");
}
fn main() {
    run();
}
#[test]
fn independently_checked_rational_graph() {
    run();
}
