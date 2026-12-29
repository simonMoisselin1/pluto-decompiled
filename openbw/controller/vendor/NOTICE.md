# BWAPI dependency notice

The candidate bridge uses BWAPI 4.4.0 and its `BWAPILIB` dependency. The
official project is <https://github.com/bwapi/bwapi> (pinned source commit
`7687da8abc4726f8366401f11ab648d421385793`). The matching release
archive is <https://github.com/bwapi/bwapi/releases/tag/v4.4.0>.

The local `BWAPI.dll` was extracted unchanged from the official `BWAPI.7z`
release archive; its MD5 is
`cf7a19fe79fad87f88177c6e327eaedc`, the supported SSCAIT 4.4.0 value.
`LICENSE.BWAPI-LGPL.txt` is the exact license file from the pinned BWAPI
source, and `LICENSE.GPL-3.0.txt` is the incorporated GNU GPL version 3 text
from the SPDX license list. This bridge does not modify `BWAPI.dll`.
