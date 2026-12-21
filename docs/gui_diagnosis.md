# sumo-gui diagnosis

Captured verbatim on this machine (no installs). `.venv/bin/sumo-gui` is a Python wrapper script, so the first ldd is not meaningful; the second ldd is on the real ELF binary.

```
$ ldd $(which sumo-gui) | grep -i 'not found'
(grep exit=1)

$ sumo-gui --version; echo exit=$?
Eclipse SUMO GUI 1.29.0
 Build features: Linux-7.0.0-1024-azure x86_64 GNU 14.2.1 Release FMI Proj GUI Intl SWIG Parquet Eigen GDAL CURL GL2PS JuPedSim_legacy
 Copyright (C) 2001-2026 German Aerospace Center (DLR) and others; https://sumo.dlr.de

Eclipse SUMO GUI 1.29.0 is part of SUMO.
This program and the accompanying materials
are made available under the terms of the Eclipse Public License v2.0
which accompanies this distribution, and is available at
http://www.eclipse.org/legal/epl-v20.html
This program may also be made available under the following Secondary
Licenses when the conditions for such availability set forth in the Eclipse
Public License 2.0 are satisfied: GNU General Public License, version 2
or later which is available at
https://www.gnu.org/licenses/old-licenses/gpl-2.0-standalone.html
SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
exit=0
$ ldd .venv/lib/python3.12/site-packages/sumo/bin/sumo-gui | grep -i 'not found'
(grep exit=1)
```

Summary: no shared libraries are missing and `--version` works (exit=0). The binary loads fine, so the silent death happens at GUI runtime (OpenGL/display init on the old AMD GPU), not at link time. Not yet investigated further.
