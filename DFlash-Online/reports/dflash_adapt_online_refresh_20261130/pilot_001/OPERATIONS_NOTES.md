# Preparation record

- Published source: 20e0e2451242451f667d819ad47d0a52163476a8, PR70.
- Final local CPU suite:110 passed,15 retained optional-backend/deprecation warnings,26.51s.
- A staging command was issued before the source transfer completed; it exited127 because stage_remote.sh was not yet present. It ran no preparation, qualification, model forward or optimizer work. Transfer continued; staging must wait for successful transfer completion and checksum validation.
- Earlier local edit helpers used a duplicated source prefix twice and raised FileNotFoundError before modifying files. Corrected absolute paths were used; no scientific work affected.
- Source staging uses the complete published DFlash-Online tree (56.32MB compressed), including inherited reports; no remote model/cache transfer. This one-time transfer is outside GPU execution. Future source updates can use the verified retained tree plus a narrow patch.
- After all GPU work completed, final compact-evidence retrieval with rsync exited127 because rsync is not installed on A800. The existing SCP path was used instead, with archive checksum verification. This is a retrieval failure, not an experimental attempt or model retry.
