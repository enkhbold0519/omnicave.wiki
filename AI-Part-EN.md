# OmniCave ② | What it took to put four AI sommeliers behind a wine cellar door

> Ask four sommeliers to judge the same bottle and they should give you four perspectives. Our first prototype gave us four variations on the same answer. Fixing that took training. Two other features, reading labels and estimating when to open a bottle, turned out to need less AI than we had planned.

## What should a cellar know about its wines?

LG’s transparent OLED technology gave us a starting point. Imagine seeing the bottles through the cellar door, then seeing a location marker and a recommendation on the same surface. Temperature and humidity control still come first. The opportunity we saw was to bring the bottle’s physical location, the owner’s drinking history, and a conversation about what to open into the same product. We did not find that combination in the products we reviewed. OmniCave is our software prototype for an LG SIGNATURE-class demo. [① Project overview in Korean](Project-Overview-KO) · [Korean version of this article](AI-Part-KO)

The door is designed as a thin client. It takes input and displays results, while the cloud handles text recognition and model inference. The paper sets a goal of less than 1 GB of local RAM, which remains to be measured on appliance hardware. The prototype uses a shared AWS backend and a separate GPU on RunPod. The model is Qwen2.5-7B-Instruct across the four features below, with different inputs, output checks, and fallbacks.

| Feature | What the model does | Evidence and fallback |
| --- | --- | --- |
| Sommelier debate | Writes a turn with one LoRA adapter per sommelier | Retrieved wine evidence. Preset responses if the model is unavailable. |
| Label recognition | Extracts structured fields from OCR lines | Label text and catalog data. Word matching if the model response is unusable. |
| Drinking windows | Explains the window that an aging table provides | Estimated or known years and aroma keywords. A fixed note if generation fails. |
| News briefing | Connects relevant news to the owner’s bottles | RSS headlines, public summaries, and cellar records. The ranked list remains available on its own. |

## 1. Four sommeliers, four ways to judge a bottle

Choose a wine on the door and four fictional sommeliers take turns. Victor values concentration and oak. Livia looks at how the fruit holds up against the acidity and tannin. Marcus puts price into the discussion. Jordan compares ratings from people who drink wines like this one. Each character is inspired by a familiar approach to evaluating wine. The figures below illustrate their scoring formats.

| Sommelier | What matters to them | Example format |
| --- | --- | --- |
| Victor Hale | Concentration, maturity, and oak | 93–95 points |
| Livia Moretti | Fruit quality in relation to acidity and tannin | FQI 1.6 |
| Marcus Reed | Quality for the price among comparable wines | 91 points, value grade B+ |
| Jordan Reyes | Community ratings within a comparable group | Top 15% of 188 wines |

The adapters handle the structured debate, and the door displays badges for supported scores. For dinner questions or follow-ups, the base model gets the character’s description, cellar records, and preferences. Owners can define a sommelier with a prompt, and characters can retain what they learn about the owner.

![Four sommeliers discuss a wine on the door display](https://raw.githubusercontent.com/enkhbold0519/omnicave/main/documents/images/screens/tasting.jpg)

### What failed ① The prompts sounded fluent, but the personalities blurred together

The base model followed the supplied years, prices, and tasting terms. It struggled to use each character’s scoring system. Three personas used their assigned scale in 0% of held-out tests. Jordan used his in 85%, but met the two-to-three-sentence limit just 30% of the time. The other three met it in 15%, 10%, and 12% of cases.

We trained a rank-16 LoRA adapter for each character, with alpha 32, targeting seven projection modules. All four use one copy of the base model. We kept the adapters separate so the server can choose the right one for each turn. To compare the two approaches, we gave them identical prompts and retrieved evidence, used wines absent from training, and sampled 40 prompts per persona at temperature 0.8. The table shows the share that passed every automated check, including scoring format, answer length, and use of evidence.

| Sommelier | Base model | Base model with LoRA |
| --- | ---: | ---: |
| Victor Hale | 0% | 100% |
| Livia Moretti | 0% | 100% |
| Marcus Reed | 0% | 100% |
| Jordan Reyes | 28% | 98% |

Both conditions passed the checks for whether years, prices, and tasting terms came from the provided evidence. The gain came from getting each persona to follow its own way of evaluating a wine. The A100 run for data generation, training, and evaluation took about two hours and cost $4.45. That was the cost of this round of experiments. The results are from rule-based scoring. We have yet to test whether owners can reliably tell the four voices apart.

### What failed ② Templates taught the format, but gave the model little room to argue

In an earlier 1.5B proof of concept, we generated training targets from templates. They showed the model where to put a score, but offered few examples of how it might argue from the same evidence. A rank-4 experiment captured some of the style and still made two factual mistakes in 40 answers. We initially ran out of memory on a local 8 GB GPU, then made the small experiment fit with a batch size of two and eight gradient accumulation steps. For the 7B run, we moved to an A100 and changed how we generated answers. A Qwen2.5-32B-AWQ teacher wrote four candidate responses per prompt. A rule-based verifier decided which candidates could teach the student.

The verifier had nine checks, covering the required scale, leakage from another scale, sentence count, years, tasting terms, prices, closeness to the evidence, prohibited names, and claims. Being strict came with a cost. Our first pass treated a word like `polished` as a tasting note even when the writer was offering an opinion. It also missed evidence already present in the preceding turn. We separated subjective style words from terms that needed explicit support and let the verifier consider the earlier turns included in the prompt. Here’s the shape of the training loop.

```text
Wine + sommelier + evidence → teacher writes four candidate turns
Each candidate             → check form, length, and claims against the prompt
Candidates that pass        → training examples for that sommelier
```

The verifier retained 1,112, 1,065, 1,060, and 892 turns in persona order. Jordan’s examples exposed a second problem: many lacked comparable community ratings. We wanted him to acknowledge a missing comparison when he needed to, without turning that response into a habit. We capped turns lacking that evidence at 35% of his training set. The final training counts were 1,048, 1,004, 999, and 227, with 64, 61, 61, and 49 in the evaluation splits. The 40-prompt comparison above used a subset of those splits.

At three epochs, each adapter took 3–11 minutes and peaked at 23–27 GiB of GPU memory. We used a 2e-4 learning rate, 8×2 batch configuration, and maximum length of 1,536. Validation was slightly worse after epoch three than after epoch two for all four.

### What failed ③ A community rating needs a meaningful comparison group

The evidence pool contained 440 wines: 300 drawn from reviews, 120 from X-Wines, and 20 from the catalog. We set 67 aside for evaluation. X-Wines makes wine attributes and roughly 21 million ratings available under CC0. The research review mirror had different constraints. We used aggregates and keywords such as score distributions, median prices, recurring aroma terms, and stated drinking windows. We kept review text and reviewer identities out of the training answers and the article. A commercial release would need wine data licensed for that purpose.

Raw averages also posed a statistical problem. Wines from different regions and grapes draw different rating distributions. We give Jordan a peer rank only within the same region, grape, and wine type, with at least 30 ratings per wine and at least five wines to compare. A figure like “top 15% of 188” becomes meaningful once you know which wines make up the 188. The evidence can also tell the model that there is no rank to give. This keeps the data and the character’s way of discussing it independently changeable.

### What failed ④ Training and serving could quietly drift apart

The adapter expects the sommelier description, wine details, earlier turns, and evidence in the structure it saw during training. CI runs `check_prompt_sync.py` against the backend and training copies. The gateway’s own check compared 235 generated prompts with the training versions, and all matched byte for byte.

```text
Debate request → gateway attaches the wine and persona evidence
               → vLLM selects the adapter → backend streams each turn over SSE
General question → base-model path with the relevant context
```

Prompt changes also mattered outside the debate. Asking the general model to follow the user’s language could produce an answer that switched languages midstream. We made English the target for base-model responses and kept the trained debate prompt in sync with its training version. The debate training data is in English. Supporting Korean sommeliers would involve collecting and evaluating responses in Korean as well as adjusting how we instruct the model.

### What failed ⑤ A rented GPU can be ready while the demo path is still broken

Our first choice of GPU was not always available, so we trained on an A100 when A40 and A6000 capacity was scarce. Bringing a fresh container up to serving took about 7.5 minutes, including installing vLLM, obtaining the weights, and loading the model. We tried keeping more of the setup on a network volume. Its file permission behavior did not work with the executable environment we needed. We kept regular data and logs on the volume and installed the runtime on the container disk. Attaching a volume also narrowed our choice of GPUs.

We had to check how replies arrived through the proxy. If the proxy buffers server-sent events, a discussion can appear all at once instead of each speaker coming in as their turns arrive. A preset answer also means that an HTTP response is insufficient evidence that a GPU is in the loop. We checked backend status and streaming events. Time to first token measured 0.05–0.07 seconds inside the model server, 0.09–0.16 seconds inside the gateway, and 1.0–1.2 seconds at the backend through the RunPod proxy. The paper’s 1.5-second goal is defined at the backend. The numbers neither isolate the time spent in each network stage nor measure when the token becomes visible on the door.

In a live API exercise, the four turns began streaming at 0.93 seconds and completed in 8.1 seconds. A directed follow-up also reached the base model. We still need measurements from a tap on the device to the response appearing on screen.

## 2. Adding a bottle from a label photo

### What failed ⑥ Looking up a name and reading an unfamiliar label are different jobs

A wine label can split one name over two lines, drop an accent during OCR, or turn `rn` into `m`. It can also faithfully return text you do not want in the vintage field: “750 ml,” “Estate bottled,” or “Since 1887.” Our first method compared words from the OCR result with the catalog. That worked well when the corresponding wine was already there. For an unfamiliar wine, a lookup had no record from which to fill the remaining fields.

We use Amazon Rekognition to get the text lines and the base model to turn them into structured fields. The label prompt says to correct OCR slips where the text supports it, distinguish an estate founding year from a vintage, and leave an absent vintage as `null`. The backend parses the result, checks the catalog, and puts the bottle in a review queue so the owner can confirm the details. This fictional label illustrates the input and one part of the output.

```text
OCR lines: Example Estate / Reserve Red / Since 1887 / 750 ml
Fields:    {"producer":"Example Estate","name":"Reserve Red","vintage":null}
```

We lacked a collection of photographed labels with verified answers, so we built a text benchmark around 300 X-Wines entries. It simulated character error rates of 0%, 3%, and 6%, as well as split and reordered lines and extra label text. Ten percent of samples omitted the vintage. For the in-catalog test we added 1,700 other entries to the 300 test wines. At temperature 0, the model processed the 300 simulated OCR outputs in 39 seconds. That run began with text and therefore excluded photography and OCR.

| Metric on simulated OCR text | Word matching | Qwen field extraction |
| --- | ---: | ---: |
| Out of catalog: producer, name, and vintage all correct | 0% | 86.3% |
| Vintage exact | 90.7% | 100% |
| Spurious vintage on a label with none | 2.7% | 0% |
| In catalog: correct wine found | 98.7% | 90.7% |
| In catalog: correct wine and vintage | 90.0% | 90.7% |

Word matching found known wines more often. The model’s cleanup could make a name harder to match, although better vintage extraction nearly closed the gap on getting both fields right. The model’s big gain was reading bottles the catalog had never seen. A follow-up experiment could try word matching first and use Qwen only when the lookup fails.

We also sent three rendered label images through the live API. For the wine outside the catalog, Qwen extracted the producer, name, vintage, and other fields. The test did not measure recognition on photos of real bottles.

## 3. Open it now or wait?

### What failed ⑦ The model had almost nothing to choose from

We first asked Qwen to select a drinking window from catalog candidates. Most cases had only one candidate. In a small pilot, even a hypothetical selector that always chose the best available option got five of 11 right. A fixed rule got eight of 11. The candidate set was the constraint. We dropped the selector and looked for a way to test estimates across a much wider set of wines.

### What failed ⑧ A missing dash hid most of our evaluation data

We parsed roughly 81,000 reviews for explicit drinking windows and initially found only about 100. In the research mirror, formatting changes had stripped the dash from entries such as `Drink 2019–2031`, leaving `Drink 20192031`. The parser assumed the two years would be separated. Once we handled the joined range, we recovered window information for 13,561 wines, of which 2,841 had both a start and an end.

We split the data 80:20 by producer, keeping wines from the same producer on the same side of the split. For the 2,730 held-out wines, we asked how far off the estimated start year was and whether the wine was too early, in its window, or past it in 2026. A model can reduce the first error and still give worse advice for the decision the owner is making today.

| Method | Start-year mean absolute error | Within ±2 years | 2026 status agreement |
| --- | ---: | ---: | ---: |
| Old rule: vintage plus 2–12 years | 3.85 years | 33.1% | 69.2% |
| **Aging table in use** | **1.27 years** | 87.3% | **87.5%** |
| Qwen base given the table | 1.27 years | 87.3% | 87.3% |
| Drinking-window LoRA | 1.20 years | 87.8% | 84.2% |

The aging table groups wines by color, grape, country, and region. It uses the median start and the length of windows that have both endpoints. A review that says “drink now through X” tells us about a wine that’s ready now. Simply aggregating the end years on that basis would bias the estimate short. We estimate the end from the start plus a duration. The base model mostly repeated the table’s figures. A dedicated LoRA trained on 10,000 rows in 29 minutes on an A40 improved the start error slightly, and lowered end-year error from 4.91 to 3.98 years. The table still matched current drinking status more often. We retained the adapter as an experiment and serve the table.

We use the model for the note, where it has a different job. Given the window and common aroma terms for young and mature wines of that style, it writes two or three sentences. `check_explanation()` looks for unsupported years, aromas, names, and first-person language. The door displays a fixed note if generation or validation fails. All 137 examples, 120 held-out wines and 17 catalog wines, passed the check. A separate live API test returned a note with `source: "model"`. Passing the text checks confirms the note uses the intended evidence. How well the suggested aromas match what someone tastes is a separate question. Port, sweet wines, and top Bordeaux are underrepresented, and their windows can come out too short. The aging table does not yet use cellar temperature or humidity history.

## 4. A news briefing for the bottles you own

We use headlines and public summaries from RSS. The ranking looks for regions, countries, producers, and grapes in the owner’s collection, placing extra weight on matches with favorites in the drinking history. The three leading stories go into the model prompt with up to two matched bottles per story. It asks the model to explain the connection in a few sentences and attach the article number to each sentence.

```text
Briefing prompt, condensed
Input: numbered headlines, public summaries, and matching bottles
Task: connect the stories to the cellar and cite the article numbers
Constraint: use only years and percentages supplied in the evidence
```

The `GET /api/briefing/ai` check looks for at least one citation, confirms that the referenced articles exist, and checks years and percentages against the provided evidence. It also applies restrictions on names and first-person wording. If a note is rejected, the ranked headlines remain available. Results are cached by user, date, and article combination, and the door checks every 30 minutes. In the live API exercise the model returned a note with numbered citations in 4.2 seconds.

## What we learned

Word matching and the aging table gave us baselines worth keeping. Models helped with unfamiliar text and with turning evidence into explanations. Fixing the dataset changed what we thought was worth training. Keeping a fallback for each feature gave the owner a usable screen when inference was unavailable, and checking backend status let us tell that case from a live response. We filter debate training examples and evaluate debate answers. Drinking notes and briefings also have runtime checks. Model credentials stay on the backend.

## What to try in the demo

Pick a wine from the inventory and open a debate. You can also look up its drinking window and see which news stories match the collection. Generated drinking notes and news briefings are door features. Android and iOS show the drinking windows and ranked news. The demo may use fallback responses when the GPU is unavailable. We verified the debate, recommendations, drinking notes, and briefing with the live model through API calls. [OmniCave live demo](https://omnicave.vercel.app)

## What could change with LG Datacenter and real hardware?

**Stable model service and local deployment.** A managed inference service could avoid repeatedly creating containers and changing connection settings. Hosting the backend and GPU closer to the appliance could shorten the request path. The current timings support investigating that option. A latency commitment would require measurements on the proposed deployment, and the privacy process would depend on the actual paths taken by user data.

**Korean sommeliers and licensed evidence.** A larger or multilingual model and Korean training examples would let us test Korean conversations on their own terms. An adapter registry could make upgrades and rollbacks manageable during service. A commercial license for wine prices, notes, and drinking windows would let us replace research aggregates. Consent-based feedback about when someone opened a bottle and whether it was ready could help test the estimates against what owners experience.

**Evidence from the cellar itself.** Entry cameras and rack weight sensors could verify the registration and location flows with real bottles. The scan interface can be extended for in-cellar camera recognition. Label photos would let us measure the effect of lighting and reflections. Temperature and humidity histories could support experiments on how a given cellar’s storage conditions affect an estimated window. These extensions are proposals. They would also need device authentication, monitoring, and a product deployment that can roll back a model safely.

The prototype gives us evidence about response format, simulated OCR, drinking-window estimates, and selected live API calls. A user trial would let us ask a different question: when someone is standing in front of the cellar, does this help them choose the right bottle with less effort?

---

*OmniCave is a Hanyang University software engineering team project. All four sommeliers are fictional.*
