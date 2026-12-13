# Source acknowledgments

## BP-EKF

BP-EKF adapts [`TrackerBP_centralized_EKF.py`](https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP_centralized_EKF.py)
from Liping Bai's [BPTargetHandover](https://github.com/BaiLiping/BPTargetHandover)
(Copyright © 2025 Liping Bai, MIT). See [Bai et al.](https://doi.org/10.1109/GLOBECOM59602.2025.11432274).

## BP-PF

The upstream particle tracker is Florian Meyer's
[meyer-ucsd/MTT-PIEEE-18](https://github.com/meyer-ucsd/MTT-PIEEE-18).
The MATLAB reference includes [`trackerBP.m`](https://github.com/meyer-ucsd/MTT-PIEEE-18/blob/d2e02df90d85aca5ad1120d80f8ba66946e903ca/trackerBP.m)
and [`performDataAssociationBP.m`](https://github.com/meyer-ucsd/MTT-PIEEE-18/blob/d2e02df90d85aca5ad1120d80f8ba66946e903ca/performDataAssociationBP.m).
See [Meyer et al.](https://doi.org/10.1109/JPROC.2018.2789427) for the method.
The intermediate Python adaptation is [`TrackerBP.py`](https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP.py)
in BPTargetHandover (Copyright © 2025 Liping Bai, MIT).

The implementation here shares the association and existence updates across
the two state representations. The [filter guide](docs/filters.md) explains
the numerical and modeling choices.

## ETT

The upstream source for ETT is Florian Meyer's
[meyer-ucsd/EOT-TSP-21](https://github.com/meyer-ucsd/EOT-TSP-21).
The MATLAB reference implements the individual-return model of
[Meyer and Williams](https://arxiv.org/abs/2103.11279) in
[`eotEllipticalShape.m`](https://github.com/meyer-ucsd/EOT-TSP-21/blob/c20402f637e9ac7775c3b6973076d7aab58b66f4/eotEllipticalShape.m)
and [`dataAssociationBP.m`](https://github.com/meyer-ucsd/EOT-TSP-21/blob/c20402f637e9ac7775c3b6973076d7aab58b66f4/_common/dataAssociationBP.m).

The intermediate Python adaptation is Liping Bai's `EOTFilterEKF` in
[BaiLiping/EO_Target_Handover](https://github.com/BaiLiping/EO_Target_Handover/blob/06436511b8ba2e53df1ed80cfbd1ff7cc667d36d/Filters/EOT/distributed_EOT/EOT_Filter_EKF.py)
(private). BP Filters retains its EKF and inverse-Wishart updates and
removes its averaging between association passes.

## NE_BP

The graph network and two-pass update adapt Mingchao Liang's
[NEBPMOT](https://github.com/Peterbotliang/NEBPMOT/tree/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea),
in particular the directed edge and node operations in [`utils/gnn.py`](https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/gnn.py)
and the correction of the association factors in [`utils/sequential_bp.py`](https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/sequential_bp.py).
See [Liang and Meyer](https://arxiv.org/abs/2212.08340) for the method.
BP Filters [trains its own weights](training/README.md) on simulated measurements.
The following notice applies to the upstream work.

```text
MIT License

Copyright (c) 2025 Mingchao Liang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Simulation and package layout

The planar scenarios, GOSPA implementation, tests, packaging and plotting
workflow adapt [RFS Filters](https://github.com/BaiLiping/RFS_Filters/tree/917907794d6a62484ca12aa8d18f3ce591d93402)
(Copyright © 2022–2026 Liping Bai, MIT). The 3D trajectories and scoring
also follow the [spatial RFS scenarios](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b).
The [project license](LICENSE) contains the MIT terms.

### MATLAB tracking reference

The original RFS Filters project credited Ángel F. García-Fernández's
[MTT](https://github.com/Agarciafernandez/MTT) for its MATLAB-to-Python
translation. We retain the [upstream notice](https://github.com/Agarciafernandez/MTT/blob/master/license.txt)
here to acknowledge that lineage.

```text
Copyright (c) 2019, Angel F. Garcia-Fernandez
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the distribution

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
