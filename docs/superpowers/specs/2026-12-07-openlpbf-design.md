# OpenLPBF design (summary)

The full, approved design is the Claude Doc "OpenLPBF design":
https://claude.ai/artifact/1iBa4eCenqmxWBm2EGosDM (approved 2026-12-07).

Key decisions: separate package from OpenWAAM; own reduced and mid-fidelity
core with optional adapters to external high-fidelity codes; eight modules
(preprocess, chamber, powder, laser, meltpool, part, spatter, defects), each
with a fast tier and a detailed tier; EOS M290-class default machine;
measured data calibrates the physics and ML models are optional plug-ins;
`amdt` Eagar-Tsai and G-code code reused with credit.
