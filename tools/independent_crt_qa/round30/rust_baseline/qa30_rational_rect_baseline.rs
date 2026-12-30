use tensor_geometry::{big_rational::BigRational,bigint::{BigInt,BigIntBudget,BigIntLimits},explicit::{Limits,PrimeField},modular_reconstruction::{ModularRectangularSystem as S,ModularRectangularSolveLimits as L,ModularRankDiscovery as D,solve_modular_rectangular_integer_system as solve,materialize_modular_rectangular_solution as materialize}};
const BIG:BigIntLimits=BigIntLimits{max_limbs:256,max_work:1_000_000_000,max_bytes:256<<20};
fn b()->BigIntBudget{BigIntBudget::new(BIG)}
fn rat(v:&str)->BigRational{let (n,d)=v.split_once('/').unwrap();BigRational::parse_decimal_parts(n,d,&mut b()).unwrap()}
fn vals(v:&str)->Vec<BigRational>{if v.is_empty(){vec![]}else{v.split(',').map(rat).collect()}}
fn ints(v:&str)->Vec<BigInt>{if v.is_empty(){vec![]}else{v.split(',').map(|s|BigInt::parse_decimal(s,&mut b()).unwrap()).collect()}}
fn prime_set()->Vec<PrimeField>{
 [2,3,5,7,11,101,103,65537,2147483647,18446744073709551557,18446744073709551533,18446744073709551521,18446744073709551437,18446744073709551427,18446744073709551359,18446744073709551337,18446744073709551293,18446744073709551263].into_iter().filter_map(|x|PrimeField::new(x).ok()).collect()
}
#[test]
fn exact_primitive_row_clear_rational_rectangular_baseline(){
 let p=prime_set();let(mut runs,mut labels,mut identities,mut cleared)=(0,0,0,0);
 for line in include_str!("fixtures/qa30_rational_rect.txt").lines(){let f=line.split('|').collect::<Vec<_>>();let(m,n,k):(usize,usize,usize)=(f[0].parse().unwrap(),f[1].parse().unwrap(),f[2].parse().unwrap());let(a,rhs,scales)=(vals(f[3]),vals(f[4]),vals(f[5]));let(aa,bb)=(ints(f[6]),ints(f[7]));let rank=f[8].parse::<usize>().unwrap();let con=if f[9].is_empty(){vec![]}else{f[9].split(',').map(|s|s=="1").collect::<Vec<_>>()};
 let mut ib=b();
 for i in 0..m{for j in 0..n{assert_eq!(BigRational::from_integer(&aa[i*n+j],&mut ib).unwrap().checked_mul(&scales[i],&mut ib).unwrap(),a[i*n+j]);cleared+=1;}for j in 0..k{assert_eq!(BigRational::from_integer(&bb[i*k+j],&mut ib).unwrap().checked_mul(&scales[i],&mut ib).unwrap(),rhs[i*k+j]);cleared+=1;}}
 let s=S{rows:m,columns:n,coefficient:&aa,rhs_columns:k,rhs:&bb};
 for discovery in [D::LargestObserved,D::ProofDriven]{
 let result=solve(s,&p,L{discovery,..L::default()},&mut b()).unwrap();assert_eq!(result.solution.rank(),rank);let cert=materialize(s,&result.solution,Limits::default(),&mut b()).unwrap();let f=n-rank;
 let mut ib=b();for j in 0..f{for i in 0..m{let mut sum=BigRational::zero(&mut ib).unwrap();for z in 0..n{let num=BigRational::from_ratio(&cert.kernel_numerators[z*f+j],&cert.denominator,&mut ib).unwrap();sum=sum.checked_add(&a[i*n+z].checked_mul(&num,&mut ib).unwrap(),&mut ib).unwrap();}assert!(sum.is_zero());identities+=1;}}
 for j in 0..k{assert_eq!(cert.particular_numerators[j].is_some(),con[j]);labels+=1;
 if let Some(num)=&cert.particular_numerators[j]{for i in 0..m{let mut sum=BigRational::zero(&mut ib).unwrap();for z in 0..n{let value=BigRational::from_ratio(&num[z],&cert.denominator,&mut ib).unwrap();sum=sum.checked_add(&a[i*n+z].checked_mul(&value,&mut ib).unwrap(),&mut ib).unwrap();}assert_eq!(sum,rhs[i*k+j]);identities+=1;}}
 }
 runs+=1;
 }
 }
 println!("{runs} rational affine baseline solves, {cleared} independently reconstructed row-clear coefficients, {labels} independent consistency decisions, {identities} original rational kernel/particular identities");
}
