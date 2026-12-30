use std::cmp::Ordering;
use tensor_geometry::{big_rational::BigRational,bigint::{BigIntBudget,BigIntLimits,BigIntError}};
const BIG:BigIntLimits=BigIntLimits{max_limbs:256,max_work:100_000_000,max_bytes:64<<20};
fn b()->BigIntBudget{BigIntBudget::new(BIG)}
fn val(v:&str)->BigRational{let (n,d)=v.split_once('/').unwrap();BigRational::parse_decimal_parts(n,d,&mut b()).unwrap()}
#[test]
fn exact_wide_canonical_rational_arithmetic_and_no_growth_comparator(){
 let(mut pairs,mut ops,mut lowcmp,mut cancelled,mut cuts)=(0,0,0,0,0);
 for line in include_str!("fixtures/qa30_rational_arithmetic.txt").lines(){let f=line.split('|').collect::<Vec<_>>();let(a,z)=(val(f[0]),val(f[1]));let cap=f[8].parse::<usize>().unwrap();let tight=BigIntLimits{max_limbs:cap,..BIG};
 assert_eq!(a.checked_add(&z,&mut b()).unwrap(),val(f[2]));assert_eq!(a.checked_sub(&z,&mut b()).unwrap(),val(f[3]));assert_eq!(a.checked_mul(&z,&mut b()).unwrap(),val(f[4]));ops+=3;
 if f[5].is_empty(){assert_eq!(a.checked_div(&z,&mut b()),Err(BigIntError::DivisionByZero));}else{assert_eq!(a.checked_div(&z,&mut b()).unwrap(),val(f[5]));}ops+=1;
 if f[7].is_empty(){assert_eq!(a.checked_reciprocal(&mut b()),Err(BigIntError::DivisionByZero));}else{assert_eq!(a.checked_reciprocal(&mut b()).unwrap(),val(f[7]));}ops+=1;
 let expected=match f[6]{"-1"=>Ordering::Less,"0"=>Ordering::Equal,"1"=>Ordering::Greater,_=>panic!()};let mut ib=BigIntBudget::new(tight);assert_eq!(a.checked_cmp(&z,&mut ib).unwrap(),expected);lowcmp+=1;
 let(w,m)=(ib.work_used(),ib.bytes_used());
 if w>0{assert!(a.checked_cmp(&z,&mut BigIntBudget::new(BigIntLimits{max_work:w-1,max_bytes:m,..tight})).is_err());cuts+=1;}
 if m>0{assert!(a.checked_cmp(&z,&mut BigIntBudget::new(BigIntLimits{max_work:w,max_bytes:m-1,..tight})).is_err());cuts+=1;}
 if f[4]=="1/1"||f[4]=="-1/1"{assert_eq!(a.checked_mul(&z,&mut BigIntBudget::new(tight)).unwrap(),val(f[4]));cancelled+=1;}
 pairs+=1;
 }
 println!("{pairs} exact pairs, {ops} operation checks, {lowcmp} minimum-input-limb comparator checks, {cancelled} cross-cancelled ±1 products at exact input cap, {cuts} one-short comparator failures");
}
