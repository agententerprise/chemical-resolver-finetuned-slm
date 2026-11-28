# Chemical Regulatory ID Resolver — Project Notes

## Current State
- **EU REACH SLM**: Trained and working. Qwen3-4B-Instruct-2507 base, LoRA r=16, alpha=32, 4-bit.
- **Training data**: 5,557 examples (name → EC number + CAS number + confidence)
- **Raw sources**: PubChem (209K), CAS list (2,141), PubChem synonyms (2,141), substance names (2,162)
- **EU regulatory lists**: SVHC (527), Annex XIV (252), Annex XVII (1,882)
- **Merged model**: `models/reach-4b-lora-merged/` (safetensors, needs GGUF conversion)
- **LoRA adapter**: `checkpoints/reach-4b-lora/`

## Migration: EU + US Chemical Compliance Substance Identifier SLM

Expanding from EU REACH only to **EU + US** chemical substance identification.

### US Data Sources (to collect)
| Source | Records | Provides |
|---|---|---|
| EPA TSCA Inventory | ~180,000 | CAS + CA Index Names |
| EPA CompTox Dashboard | ~2,000,000 | CAS, DTXSID, synonyms |
| FDA UNII Database | ~80,000 | UNII + CAS |
| CERCLA 40 CFR 302.4 | ~600 | Hazardous substances + CAS |
| PubChem (already have) | 209,746 | Universal, covers both |

### Extended Output Format
```json
{
  "ec_no": "215-290-6",
  "cas_no": "1319-46-6",
  "unii": "XXXXXX",
  "tsca_id": "...",
  "confidence": "high"
}
```

### Next Steps
- [ ] Scope US data collection pipeline
- [ ] Collect TSCA Inventory, FDA UNII, CERCLA lists
- [ ] Generate US training examples (same format as EU)
- [ ] Combine EU + US training data
- [ ] Retrain LoRA on combined dataset
- [ ] Convert merged model to GGUF
- [ ] Deploy on dedicated port

### Naming
Working title: **EU Regulatory Compliance Assistant — Chemical ID Resolver**
Final brand name: TBD (business-facing, not tech-facing)

### Target Market
- US life sciences companies (pharma, biotech, agri-tech, cosmetics, diagnostics)
- Companies that export to EU and need both US and EU regulatory IDs
- Any company touching chemicals in multi-regulation environments
