<!-- claims-header -->

# Diagnostic Run `2026-12-16-wo3c-d2-c-cold-v2`

- Pre-BAR0 `pcie_upgrade_tool` `/usr/bin/loader.bin` EROFS exit under `-v /:/host:ro` (`0` BAR writes, `0` DMA); fixed via explicit writable `upgrade_tmp` arg.
