# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import torch
print("torch", torch.__version__)
print("xpu available:", torch.xpu.is_available())
print("device:", torch.xpu.get_device_name(0) if torch.xpu.is_available() else "-")
a = torch.randn(64,64, dtype=torch.bfloat16, device="xpu")
b = torch.randn(64,64, dtype=torch.bfloat16, device="xpu")
c = a @ b
torch.xpu.synchronize()
print("matmul ok:", c.shape, c.dtype)
