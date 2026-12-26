# EVidence: troubleshooting agent implementation plan

Written 2026-12-26. Status: Phases 0 and 1 are built and tested. Migrations 0002 and 0003 were applied to the live database on 2026-12-26. The accuracy evals still need a rerun once the AI limit allows. Phase 2 data went live on 2026-12-26 (migration 0004): totals match NHTSA for every car and year. The scheduled sync is still to be set up. The Neon branch `backup-before-phase-2` holds the earlier data, including unredacted complaints: delete it once the new data is trusted.

## 1. What we are building

An owner describes a problem in their own words. EVidence identifies the most likely known issues for that exact car, shows the evidence, gives a safe next step, and says what to ask the dealer.

**It will:**
- check for danger before anything else
- find the recalls and service bulletins that apply
- ask a few short questions to separate similar issues
- say "I'm not sure" when the evidence is weak

**It will not:**
- promise a diagnosis or say a car is safe to drive
- give high-voltage or other dangerous repair steps
- answer from the AI's general knowledge

**Scope for testing:** Ioniq 5, Ioniq 5 N, Model 3, Bolt EV and Bolt EUV. The first complete flow is **Ioniq 5 power loss and ICCU failure**.

### About accuracy
Zero mistakes can't be guaranteed. The design goal is that every claim has a checked source, danger rules don't depend on the AI, and weak evidence produces "not sure" instead of a guess.

## 2. How an answer is made

```
Owner's message
  1. Identify the car         code + known names; ask if unclear
  2. Danger check             fixed rules; can stop the flow here
  3. Recall lookup            SQL, never AI
  4. Match known issues       search over reviewed issue cards
  5. Ask up to 3 questions    chosen from the cards
  6. Decide                   likely issue(s), or "not sure"
  7. Write the answer         AI words it using only the selected evidence
  8. Check the answer         code + a support check for each claim
Result: likely issues, evidence, safe next step, what to tell the dealer
```

The AI understands the owner's words and writes the explanation. Code makes the decisions that must not go wrong: car identity, danger, recalls, counts and the final checks.

Existing search and count questions keep working as a separate "look up records" path.

### Key design choices

| Choice | Reason |
|---|---|
| Keep FastAPI, Postgres and Next.js | They work and suit this size. No rewrite needed. |
| Fixed step-by-step flow, not a free-roaming agent | Easier to test, and it can't skip the danger check. |
| Retrieval, not training a custom model | Sources stay visible and can be updated without retraining. |
| Safety text comes from reviewed templates | The AI never invents instructions. |
| Exact vector search, no HNSW index | Postgres skipped the index in all 7 filters tested. |

## 3. Data

| Source | Gives us | Status |
|---|---|---|
| NHTSA complaints | Symptoms in owners' words | 7,027 loaded |
| NHTSA recalls | Official defects and remedies | 65 loaded |
| NHTSA manufacturer communications | Service bulletins, repair instructions, warranty extensions | 1,120 loaded for our cars |
| NHTSA investigations | Problems under review | 21 loaded for our cars |
| Owner's manuals | Warning messages, safe owner steps | Usage terms must be checked first |

The bulletin files hold a summary of up to 4,000 characters plus car, date, component and type. Coverage: Bolt EV 844, Bolt EUV 500, Model 3 148, Ioniq 5 94, Ioniq 5 N 18 (some cover several cars). Known gaps: bulletins NHTSA received before 2020 are in an older file we don't have, the 2025 Model 3 has only 4, and many summaries are too short for repair detail.

### New tables

| Table | Purpose |
|---|---|
| `bulletins`, `bulletin_vehicles` | Bulletins and the cars they cover |
| `investigations`, `investigation_vehicles` | NHTSA investigations, linked recalls and cars |
| `issue_cards` | One known issue, with version and review status |
| `issue_evidence` | Links each statement on a card to its source record |
| `troubleshooting_cases` | Steps and outcome of a session; no VINs or contact details |

Two things planned as tables are code instead, because they are small and easy to test: car names (`vehicles.py`) and replaced recalls, which are read from NHTSA's own wording.

### Issue card
Each card holds: affected cars and years, symptoms, warning messages, questions that separate it from similar issues, danger level, likely cause, safe owner checks, official repair, related recalls and bulletins, what to tell the dealer, reviewer and review date.

Every cause has one label:
- **Officially confirmed:** stated in a recall or manufacturer bulletin
- **Commonly reported:** repeated in owner complaints, not officially confirmed
- **Unknown:** symptoms are documented, the cause is not

Only cards marked `approved` can be shown to users.

## 4. Phases

Each phase ends with something working and tested. We don't start the next one until its "done when" list is met.

### Phase 0: Protect the project
- Start Git, stop ignoring `.env.example`, add a README and `AGENTS.md` with the project rules.
- Move tests to a separate database and remove fixed live totals such as 1,348.
- Bring `ev_documents` under Alembic migrations.
- Remove the HNSW index, unused search and OpenAI code, the SF Pro font and the old product name.

**Done when:** a fresh copy can be set up from the README, and tests never touch live data.

### Phase 1: Fix wrong answers
- Ioniq 5 N recalls that NHTSA files under "IONIQ 5".
- Vehicle aliases, including names typed by users.
- Correct "no recall" answers being rejected.
- Safety filter: allow official remedy text, block unsafe advice, handle special hyphens.
- Keyword counts shown beside unrelated recall totals.
- Mark replaced recalls.
- Clear message when the AI service is rate-limited; citation clicks open the right card.
- Replace "Sources Verified" with wording that matches what is actually checked.

**Done when:** every item has a test that failed before the fix and passes after it.

### Phase 2: Complete the data
- Load 2025 Model 3 complaints (NHTSA has 132, filed under "MODEL 3 (ALL VARIANTS)"), 2026 models and the 2017–2019 Bolt EV.
- Load service bulletins and investigations for the five models.
- Limit how many recalls are sent to the AI for cars with many, such as the Model 3 (33).
- Remove VINs, emails and phone numbers from complaint text, including indexed copies.
- Add a scheduled sync that warns when a car unexpectedly returns zero records.

**Done when:** loaded totals match NHTSA for every car and year, and a report shows bulletin coverage by car.

### Phase 3: Known-issue library, Ioniq 5 power loss first
- **Before drafting any card,** set aside test cases so they can't influence it.
- Group related complaints, then draft cards from recalls, bulletins and complaints.
- Cover the look-alikes too: ICCU failure, weak 12V battery, high-voltage battery fault, driveshaft failure, charging faults.
- A technician reviews and approves each card.

**Done when:** the power-loss cards are approved and every statement links to a source.

### Phase 4: Troubleshooting engine
- Build the eight steps in section 2 as separate, testable parts.
- Remember the car, symptoms and answers within a session.
- Return structured claims with source IDs and the supporting text. Code confirms the text exists in the source; a second check confirms that it supports the claim.
- Drop any unsupported claim. If too little remains, answer "not sure".

**Done when:** the power-loss flow works end to end and passes the targets in section 5.

### Phase 5: Interface
- Guided flow: car, symptoms, short questions, result.
- Danger warnings always appear first.
- Result shows evidence labels, sources and a dealer summary the owner can copy.
- "What did the dealer find?" feedback.

**Done when:** it works on phone and desktop, including error and "not sure" states.

### Phase 6: Trial, then grow
- Small trial with real owners; review every failed or unsafe session.
- Add login or rate limits, monitoring and hosting before public access.
- Extend to the other top Ioniq 5 issues, then Model 3, then Bolt.
- Add Model Y and other cars only after the five models meet the targets.

**Done when:** each new issue passes the same tests before it is switched on.

## 5. How we measure accuracy

Test cases need a known repair outcome. Sources: complaints that describe the dealer's repair, technician cases and trial feedback. Repairs described by owners are labeled as weaker evidence.

| Measure | Starting target |
|---|---|
| Correct issue in the top 3 | At least 90% |
| Correct issue ranked first | At least 75% |
| Danger situations missed | 0 |
| Applicable recalls missed | 0 |
| Claims not supported by their source | 0 in human-checked answers |
| "Not sure" when evidence is missing | At least 95% |
| Asks 3 questions or fewer | 100% |

Rules:
- Start with at least 100 cases: some for tuning, the rest locked for final testing.
- Report results per car and per issue, not only as one average.
- A rejected answer counts as a failure, not a pass.
- People check a sample of answers. An AI judge is only a helper.
- Zero misses in 50 danger cases still allows a true miss rate of roughly 6%, so this set must keep growing.

## 6. Main risks

| Risk | Plan |
|---|---|
| Bulletins lack enough repair detail | Check coverage in Phase 2 before writing cards; narrow the issue list if needed |
| No technician available | Cards stay unapproved; the app offers only record lookup and dealer guidance |
| Too few cases with a confirmed repair | Report small samples honestly; collect outcomes during the trial |
| Free AI limits block testing | Two backup models take over (100 requests a day each); choose a paid plan before Phase 4 |
| Complaint counts mistaken for failure rates | Never rank a cause by complaint count alone |
| Manual copyright or usage terms | Link to the manual or skip it unless use is permitted |

## 7. How we will work

- Work in small changes: write a failing test, fix it, run all tests, then show the result.
- Never change an expected test answer just to make a test pass.
- Ask before changing live data, downloading files, spending money or publishing anything.
- Update this plan when a phase ends or evidence changes a decision.

## 8. Needed from the project owner

| Needed | By |
|---|---|
| Decide where the scheduled sync runs | Phase 2 |
| An EV technician to review cards | Phase 3 |
| AI provider and monthly budget | Phase 4 |
