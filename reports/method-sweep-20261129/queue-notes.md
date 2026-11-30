# Launch observations

- All variants submitted with inferno/nice0; scheduler priority250002 at launch.
- Commoncalibration16349004 running onH200; Cλ1/10 training16349016/16349018 running onA100. FullcheckpointSHA andCUDA preflight passed for allthree.
- Cλ0.1 attempt16349014 failed CUDAinit onH100 nodeatl1-1-03-010-1-0 beforemodel loading; oldeval16349015 cancelledbydependency. Retried as16349283→16349284 withnodeexcluded. Originalfailurefiles retained inrun attempts/16349014 andSlurmlogs.
- PACE expanded multipletrainingpartitions toincludeV100. ExplicitA100|H100|H200|L40S featuresadded toallpendingtrainingjobs; excludedfaultynode.
- W&B mirrorCPUjob16349050 succeeded for8runs; https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl .
- Accountquery17:33: balance$39.51, reserved$39.48, available$0.03. Reservations are not actual spending. Somependingjobs reportAssocGrpBillingMinutes. Fundingquestion sent; continueexistingjobs withoutloweringQOS.

- 2026-11-29 17:45 EST: fresh paid balance $39.14, available $0.03. Shared reservations include other group jobs. Existing three sweep jobs continue; no new credit assumed. PACE official paid-account workflow requires staff contact; whether this account needs prepaid credits or a postpaid limit increase is unconfirmed. No published immediate/weekend processing guarantee found.
- Startup observation: read-only sequential prefetch of ~3.80GB mapped libraries in each running allocation completed in ~19s. Afterwards all three server logs advanced through checkpoint restoration (7.12s on H200; 4.38s/4.37s on A100). No training throughput yet; not an evaluation result. Frozen code/settings unchanged.
