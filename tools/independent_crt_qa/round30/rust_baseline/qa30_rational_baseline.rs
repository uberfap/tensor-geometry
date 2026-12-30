use tensor_geometry::{big_rational::BigRational,bigint::{BigIntBudget,BigIntLimits},explicit::{Limits,big_rational_tensor::BigRationalDenseTensor},network_plan::{NetworkIndex,NetworkPair},network_execute::{LabeledBigRationalTensor as T,DenseNetworkLimits,SparseNetworkLimits,DenseNetworkOrder as D,SparseNetworkOrder as S,execute_big_rational_dense_network as dense,execute_big_rational_sparse_network as sparse}};
const BIG:BigIntLimits=BigIntLimits{max_limbs:256,max_work:1_000_000_000,max_bytes:256<<20};
fn b()->BigIntBudget{BigIntBudget::new(BIG)}
fn rat(v:&str)->BigRational{let (n,d)=v.split_once('/').unwrap_or((v,"1"));BigRational::parse_decimal_parts(n,d,&mut b()).unwrap()}
fn vals(v:&str)->Vec<BigRational>{v.split(',').map(rat).collect()}
fn uu(v:&str)->Vec<usize>{if v.is_empty(){vec![]}else{v.split(',').map(|x|x.parse().unwrap()).collect()}}
#[test]
fn direct_arbitrary_rational_network_baseline(){
 let(mut runs,mut outputs,mut wider)=(0,0,0);let(mut dw,mut db,mut sw,mut sb)=(0u128,0u128,0u128,0u128);
 for line in include_str!("fixtures/qa30_mixed_rational.txt").lines(){let f=line.split('|').collect::<Vec<_>>();let idx=uu(f[0]).into_iter().zip(uu(f[1])).map(|(label,e)|NetworkIndex{label,cardinality:e as u64}).collect::<Vec<_>>();
 let labels=f[2].split(';').map(uu).collect::<Vec<_>>();let extents=f[3].split(';').map(uu).collect::<Vec<_>>();let data=f[5].split(';').map(vals).collect::<Vec<_>>();
 let expected=vals(f[8]);let output_labels=uu(f[6]);let output_extents=uu(f[7]);let pairs=if f[12].is_empty(){vec![]}else{f[12].split(';').map(|v|{let v=uu(v);NetworkPair{left:v[0],right:v[1]}}).collect::<Vec<_>>()};
 let tensors=data.iter().zip(&extents).map(|(v,e)|BigRationalDenseTensor::new(e,v,Limits::default(),&mut b()).unwrap()).collect::<Vec<_>>();let sparse_t=tensors.iter().map(|t|t.to_sparse(Limits::default(),&mut b()).unwrap()).collect::<Vec<_>>();let di=tensors.iter().zip(&labels).map(|(tensor,labels)|T{labels,tensor}).collect::<Vec<_>>();let si=sparse_t.iter().zip(&labels).map(|(tensor,labels)|T{labels,tensor}).collect::<Vec<_>>();
 for (d,s) in [(D::Greedy,S::Greedy),(D::Schedule(&pairs),S::Schedule(&pairs))]{
 let mut ib=b();let r=dense(&idx,&di,d,DenseNetworkLimits::default(),&mut ib).unwrap();assert_eq!(r.plan.output_labels,output_labels);assert_eq!(r.tensor.shape().extents(),output_extents);assert_eq!(r.tensor.entries(),expected);dw+=r.arithmetic_work as u128;db+=r.arithmetic_requested_bytes as u128;
 let mut ib=b();let s=sparse(&idx,&si,s,SparseNetworkLimits::default(),&mut ib).unwrap();assert_eq!(s.plan.output_labels,output_labels);assert_eq!(s.tensor.shape().extents(),output_extents);let exp=expected.iter().enumerate().filter(|x|!x.1.is_zero()).map(|(i,v)|(i,v.checked_clone(&mut b()).unwrap())).collect::<Vec<_>>();assert_eq!(s.tensor.entries(),exp);sw+=s.arithmetic_work as u128;sb+=s.arithmetic_requested_bytes as u128;
 runs+=2;outputs+=expected.len()*2;wider+=expected.iter().filter(|v|v.numerator().try_to_i128().is_none()||v.denominator().try_to_i128().is_none()).count()*2;
 }
 }
 println!("{runs} direct rational baseline executions, {outputs} independent output comparisons ({wider} wide); dense integer work/bytes {dw}/{db}, sparse {sw}/{sb}");
}
