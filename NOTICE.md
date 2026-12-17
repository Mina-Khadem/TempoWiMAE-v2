# Third-party notices

Parts of the Transformer implementation are adapted from the projects below. Keep these notices in
every redistribution.

| Component | Files | Upstream project | License |
|---|---|---|---|
| Transformer block, multi-head attention with query and value bias, MLP, patch embedding, sinusoidal positional encoding | `tempowimae/model.py` | [VideoMAE](https://github.com/MCG-NJU/VideoMAE) | CC BY-NC 4.0, with parts under MIT and Apache 2.0 |
| Origin of the block and attention structure used by VideoMAE | same file | [BEiT](https://github.com/microsoft/unilm/tree/master/beit) | MIT |
| Origin of the layer and initialisation conventions used by VideoMAE and BEiT | same file | [pytorch-image-models (timm)](https://github.com/huggingface/pytorch-image-models) | Apache 2.0 |

## VideoMAE

The VideoMAE repository states: "The majority of this project is released under the CC-BY-NC 4.0
license as found in the LICENSE file. Portions of the project are available under separate license
terms: SlowFast and pytorch-image-models are licensed under the Apache 2.0 license. BEiT is licensed
under the MIT license."

License texts: https://github.com/MCG-NJU/VideoMAE/blob/main/LICENSE and
https://creativecommons.org/licenses/by-nc/4.0/legalcode.

## microsoft/unilm (BEiT): MIT License

```
The MIT License (MIT)

Copyright (c) Microsoft Corporation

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

## pytorch-image-models (timm): Apache License 2.0

```
Copyright 2019 Ross Wightman

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

The full text is available at https://www.apache.org/licenses/LICENSE-2.0.

## Data

| Data | Source | License stated by the source |
|---|---|---|
| Pretraining datasets D1-D16 | [WiFo](https://github.com/PKU-PCNI/WiFo) | Apache 2.0 for the part hosted on [Hugging Face](https://huggingface.co/datasets/liuboxun/WiFo-dataset); none stated for the pretraining files |
| Localization data | [SoM2025 challenge](https://huggingface.co/datasets/PPASS/som2025) | None stated |

The channel-estimation, channel-prediction and beam-prediction data were generated with
[Sionna RT](https://github.com/NVlabs/sionna) (Apache 2.0).
