# B10b frozen primary FP32 attempt — strict numerical STOP, partial 2/8
No optimizer, no changed checkpoint, no completed study/COMPLETE, no eval mode rows. Separate primary two-group prereg from B10 first finer-decomposition failure. Exact checkpoint public exp11c SHA621d801e2c322372a8872cfd7bd0ab1d13dd631cab38621620d23c999b610a56 and original historical loss. Before execution fresh math seed194751, 8 planned train and8 eval batch4.
 
Actual train batch0 and1 passed exact stock scalar sum (absolute0) and primary full-gradient decomposition relL24.359574259e−6/3.493730639e−6 (within5e−6), each tensor scaled maxabs criterion passed. Both verified original full state, parameters, flags and RNG restored, 36 ephemeral BN buffers changed during each actual stock train forward. No optimizer. Descriptive partial only:
   
| train batch | clean/nonclean full grad ratio | clean vs nonclean cosine | clean_raw (clamp50) | target-crop signed gdiff |
|---|---:|---:|---:|---:|
| 0 | .0821673 | .0749247 | .201538 (not clamped) | .161060 |
| 1 | 2.451621 | .416341 | .923019 (not clamped) | .102559 |
   
These two rows differ drastically. They cannot establish the prereg transfer criterion ≥6/8 unclamped ratio>2 and median>2; no robust positive/negative conclusion. Third train batch primary full=nonclean+clean gradient sum relL2 **5.120170984417201e−06** exceeded original fixed5e−6, maxabs .00012874603271484375. Actual registered error exit1 at batch2; earlier two rows preserved. No threshold adjustment, new precision route or repeated seed. B10 first finer nonclean=fidelity+leak sum failure also remains separate (rel4.0432819515e−5/maxabs.0045223236). Neither numerical parity failure proves a stock loss bug or model performance problem. No real data, speech intelligibility, C1, E6, production or learned quality claim. Stop this frozen decomposition lane under the strict rule.

B10b original PLAN SHAafd091cd824a6b2bc40e258efa09b5d9e65771bd23599f632b40f30dcba6fd25.
train-00 SHA9f021597118cdafe8461264123c5dc6740e5fe4e93c14882e5ab82d3a7da1c55.
train-01 SHAf59ef3da48c755b687770d1475a2e01ff862a50ae8274bdff3e6570695a26ed6.
Raw stderr SHA6ec539b966d58f5f5673e5667b559d77062e945151f051becf3da04a027c4ea0.
