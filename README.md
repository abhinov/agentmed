# AgentMed

**When should a medical AI hand a case to a doctor?**

AgentMed is a research prototype that tests one answer on retinal scans for diabetic retinopathy (DR). One vision model grades each scan. A second model is called in when the first is unsure or sees severe disease. If risk stays high, the scan is flagged for human review.

On 455 public scans, the second model improved on the first. But the router failed at its most important job: it passed 133 scans with moderate or worse disease as safe, because the first model was 100% confident and wrong.

> **Not for clinical use.** AgentMed is not a medical device, has not been clinically validated, and must not be used to diagnose or triage patients.

[Live demo](https://huggingface.co/spaces/beabhinov/agentmed) · [Results](#results) · [What I learned](#what-i-learned) · [Run it](#run-it)

## How it works

1. **Maker:** Llama 3.2 90B Vision grades the scan from 0 (no DR) to 4 (proliferative DR) and reports its confidence.
2. **Router:** the scan goes to a second model if the Maker's confidence is below a fixed threshold (96 for Llama) or its grade is 3 or higher.
3. **Checker:** GPT-4o grades the same scan independently. If it returns a valid grade, that grade replaces the Maker's.
4. **Risk score:** confidence and disagreement combine into one of three outcomes: auto-triage, review required, or hard deferral.

Scans that skip the Checker are marked for auto-triage.

## Results

Tested on 455 scans from the [IDRiD](https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid) dataset, scored on an exact match with the dataset's 0–4 grade.

| Approach | Exact-grade accuracy | Moderate or worse DR detected |
|---|---|---|
| Llama alone (Maker) | 41.98% (191/455) | 171/304 (56%) |
| GPT-4o alone (separate run) | 45.27% (206/455) | 185/304 (61%) |
| **AgentMed (Llama + GPT-4o)** | **46.15% (210/455)** | **167/304 (55%)** |

Always guessing the most common grade would score 34.29%. In the GPT-4o-only run, five scans returned no valid grade and are counted as wrong.

**What worked**

- The Checker was called on 171 scans (37.58%), not all 455.
- It corrected 51 Maker errors and overturned 32 correct grades, a net gain of 19 scans over Llama alone.

**What didn't**

- AgentMed did not clearly beat GPT-4o alone. The gap is four scans.
- It detected slightly less moderate-or-worse disease than either model alone.
- It marked 327 scans as safe for auto-triage. Of those, 133 had moderate or worse DR but were graded as no DR, including 49 with severe or proliferative disease.

## What I learned

**A model's stated confidence is not a safety signal.** Llama gave the same confidence every time it gave the same grade:

| Llama's grade | Stated confidence | Scans |
|---|---|---|
| 0 (no DR) | 100% | 284 |
| 2 (moderate) | 80% | 45 |
| 3 (severe) | 90% | 126 |

Because "no DR" always came with 100% confidence, those scans never reached the Checker. That is where all 133 dangerous misses were.

**A second opinion only helps if the right cases reach it.** The Checker could not fix errors it never saw. Run on its own, GPT-4o graded 32 of those 133 scans as moderate or worse, so better routing would help but would not be enough.

**Accuracy is the wrong headline metric for triage.** Accuracy rose while detection of moderate-or-worse disease fell slightly. For triage, the first question is how many sick patients were told they were fine.

## What I would change next

- Send a random sample of confident "no DR" results to the Checker, and measure the miss rate.
- Route on measured error rates or agreement across repeated runs, not self-reported confidence.
- Set a sensitivity target first, then reduce cost within it.
- Replace the hand-set model weights in `consensus_engine.py` with measured values.
- Test on a second dataset, against a purpose-built DR classifier.

## Limits

- One small public dataset, one run per model, and no separate test set.
- The GPT-4o-only run used an earlier, single-model version of `src/pipeline.py` that is not in the repo.
- The grades come from general-purpose models, not models trained for retinal imaging.
- Thresholds are fixed. `consensus_engine.py` can suggest a new one from past results, but it does not update itself.
- The model weights in `consensus_engine.py` (such as 0.92 for GPT) are assumptions, not measured accuracy.
- Cost savings were not measured. The Checker call rate is the only evidence here.
- The demo is simpler than the pipeline. It sends every scan to both models, tells the second model the first one's grade, and uses a fixed rule.

## Run it

You need Python 3, an [OpenAI API key](https://platform.openai.com/), an [NVIDIA API key](https://build.nvidia.com/) and your own copy of IDRiD.

```bash
pip install openai pandas numpy pillow python-dotenv tqdm tenacity streamlit
export OPENAI_API_KEY="your-openai-key"
export NVIDIA_API_KEY="your-nvidia-key"
```

Grade a folder of scans:

```bash
python src/pipeline.py --maker llama --checker gpt --dataset_dir data/images
```

This writes `results_llama_gpt_images.csv`. If a run stops, run the same command again and it continues from the last saved scan.

To score the results, add `data/ground_truth/ground_truth.csv` with the columns `image_filename` and `true_grade`, then run:

```bash
python src/compare_architectures.py
```

To start the demo locally:

```bash
streamlit run app.py
```

Scans are sent to OpenAI and NVIDIA. Do not use identifiable patient data.

## Code

| File | Purpose |
|---|---|
| `src/pipeline.py` | Runs the Maker, router and Checker over a folder |
| `consensus_engine.py` | Scores risk and suggests thresholds from past results |
| `src/compare_architectures.py` | Compares the Maker alone with the full pipeline |
| `app.py` | Streamlit demo |

## License

[MIT](LICENSE)
