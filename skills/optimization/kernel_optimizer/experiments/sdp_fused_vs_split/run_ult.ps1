# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

param([string]$dir)
$env:PATH = "C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\2026.1\bin\compiler\lib\windows;$env:USERPROFILE\miniforge3;" + $env:PATH
$exe = Join-Path $dir 'ult.exe'
$out = & $exe 2>&1
$code = $LASTEXITCODE
$out | Where-Object { $_ -match 'ULT_RESULT|error|Error|abort' } | Select-Object -First 5
Write-Output "EXIT_CODE=$code"
