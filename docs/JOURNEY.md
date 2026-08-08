# The journey: from spec to shipped package

This document tells the whole story — what was asked for, how the idea
was tested, what broke and why, and how the architecture ended up where
it is. It's written for a reader who is *not* already fluent in
information retrieval or machine learning: every technical term gets a
plain-English explanation the first time it matters, and there's a full
[glossary](#glossary) at the end. If you already know what BM25 and
cosine similarity are, skim past the callout boxes.

If you just want to *use* the package, see [README.md](../README.md) and
[GETTING_STARTED.md](GETTING_STARTED.md) instead — this document is about
*why it's built this way*, which is useful context but not required
reading to get value out of it.

---

## 1. The problem, in plain language

Imagine a customer support chatbot for a bank. Customers type things like:

> "how do i close my savings acct"
> "APR?"
> "cancel account pls"
> "why was my account closed"

Some of these the bot can answer. Some it can't — and when it can't, it
falls back to a generic "sorry, I didn't understand" response. Every one
of those failures gets logged. Over two years, a bank might accumulate
**millions** of these "fallback" messages.

Somewhere in that huge pile of failed conversations are patterns: lots of
people asking about closing accounts, lots of people asking about fees,
lots of people asking things the bot genuinely should be able to answer
if someone just wrote the content for it. The job of a content analyst is
to go digging through that pile, find those patterns, and decide what new
help-content to write.

Today, that's done by hand — an analyst scrolls through logs, eyeballing
utterances, until they've found enough examples of one need to be
confident it's worth writing content for. **This does not scale.** As the
log grows, manual review either takes longer or gets shallower.

The ask: build a system where an analyst types a short description of
what they're looking for ("customers wanting to close their savings
account"), and the system searches the historical log and hands back a
curated set of maybe 50-200 real examples — diverse, accurate, and with
an explanation for why each one was picked.

### The constraint that shapes everything

The obvious modern approach to "search millions of texts for the ones
that mean the same thing as my query" is **semantic search**: convert
every piece of text into a list of numbers (an *embedding*) that captures
its meaning, then find utterances whose numbers are close to your
query's numbers. This works well — but it requires computing an embedding
for every single utterance in the corpus *before* you can search it, and
doing that for millions of rows costs real time and, if you're using a
paid API, real money.

> **What's an embedding?** A list of numbers (typically a few hundred to
> a few thousand of them) that a machine-learning model produces from a
> piece of text, such that texts with similar *meaning* end up with
> similar number-lists, even if they don't share any of the same words.
> "How do I close my account" and "I want to cancel my account" would
> get very close number-lists, even though only one word overlaps.
> Comparing two embeddings (usually with *cosine similarity* — see the
> glossary) tells you how semantically similar two pieces of text are.

The spec this system is built from — reproduced in full in
[POC-SPEC-V2.md](../POC-SPEC-V2.md) if you want the original, unedited
ask — makes an explicit bet: **don't require those embeddings to exist
up front.** Instead, use cheap, old-fashioned text search first to
narrow a huge corpus down to a small pile of plausible candidates, and
only compute embeddings for *that* small pile. If it works, the
expensive step (embeddings, and later an LLM double-check) scales with
how big your *candidate pile* is, not how big your *whole corpus* is —
which stays small and cheap no matter how many millions of rows the
corpus grows to.

That's the entire architectural thesis this project set out to validate:
**does "cheap search first, expensive search second, only on survivors"
actually work as well as just embedding everything?**

---

## 2. How this was actually validated

There's no real bank, no real chatbot, and no real two-year fallback log
sitting around to test this on. What we had access to instead: a public
dataset of about 1.26 million real Quora questions (via Hugging Face's
`SetFit/insincere-questions`) — genuinely messy, short, informally
written human questions, from a *prior, related project in the same
codebase* that used the same corpus as a stand-in for "chatbot fallback
utterances" for a different (but related) validation exercise.

Reusing it here served two purposes: it's real text with real
misspellings and fragments (not synthetic strings invented to make the
system look good), and — more importantly — that prior project had
already built something extremely useful: **a small, honest ground-truth
benchmark.**

> **Why you can't just eyeball whether a search system "works"**
> If you type one query and look at the top 10 results, and they look
> good, you've learned almost nothing about whether the SYSTEM is good —
> you've learned whether it works for *that one query*, on *that one
> day*, and you (the person judging it) already know what a good answer
> looks like, which biases your judgment. A benchmark fixes this: you
> pick a handful of topics, get an *honest, independent* label for which
> historical utterances truly belong to each topic, and then you can
> measure — not guess — how well any given search approach recovers
> those known-correct utterances.

The prior project had built exactly this: nine topics (things like
"stock market investing," "visa and immigration," "weight loss"), each
with a set of real utterances confirmed to belong to that topic through
an independent process (a keyword search followed by an AI model
double-checking each candidate one at a time — deliberately *not* using
embeddings or clustering, so the ground truth couldn't be circularly
"proving" the same technique it would later be used to grade).

This became the benchmark: for each of the nine topics, a handful of
known-good example utterances were given to the system as the analyst's
input, and the *rest* of that topic's known-good utterances were held
back as an answer key. If the system could find most of the held-back
answers — without being told what they were — and without pulling in a
lot of *wrong* answers along the way, that's real evidence it works.

### The two numbers that matter

Every experiment in this project comes down to two competing measurements:

- **Precision**: of everything the system handed back, what fraction was
  actually correct? A system that returns 100 examples where 95 are
  genuinely on-topic has 95% precision.
- **Recall**: of everything that *should* have been found, what fraction
  did the system actually find? If there are 300 true examples of a topic
  in the corpus and the system surfaces 150 of them, that's 50% recall.

These two pull against each other. A system that returns *nothing* has
perfect precision (zero wrong answers!) and zero recall (found nothing
useful). A system that returns the *entire corpus* has perfect recall and
terrible precision. The whole design challenge is finding a good balance
— and, per the spec, also making sure the results aren't 200 near-copies
of the same sentence (that's what "diversity" scoring is for).

---

## 3. What the system actually does (the short version)

```
Analyst types a topic + description + a couple of examples
        │
        ▼
Cheap text search across the ENTIRE historical corpus
(exact keyword matches, a statistical "which words are unusually
common in this topic" scoring method called BM25, fuzzy matching
for misspellings, exact-phrase matching)
        │   e.g. 120,000 utterances → 800 plausible candidates
        ▼
NOW compute embeddings — but only for those 800, not the 120,000
        │   800 → 140 that are genuinely semantically close
        ▼
Group the survivors into natural sub-topics (clustering), remove
near-duplicates, and pick a diverse, high-quality subset up to
the analyst's budget (default 200)
        │   140 → 25 final curated examples, covering different angles
        ▼
Optional: ask a language model to double-check each finalist
        │
        ▼
Curated dataset, each example labeled with WHY it was picked
```

Each stage is described in full technical detail in
[CONFIGURATION.md](CONFIGURATION.md); this section is the plain-language
version.

**Stage 1 — cheap text search.** This runs over the whole corpus, so it
has to be fast and can't use anything expensive. It uses several
different simple techniques at once (see the glossary for BM25/TF-IDF/
fuzzy matching) and combines their results, because each technique alone
misses things the others catch. A misspelled word slips past exact
keyword search but not fuzzy matching; an unusual phrasing slips past
fuzzy matching but might still share enough words to score well on BM25.

**Stage 2 — embeddings, but only for survivors.** This is the
expensive step, and it's why Stage 1 exists: by the time we get here,
we're computing embeddings for maybe a few hundred to a couple thousand
utterances, not a whole corpus. On ordinary hardware this takes single-
digit seconds; done naively over a multi-million-row corpus, the same
step would take hours and, against a paid API, cost real money — *every
single time an analyst runs a search.*

**Stage 3 — clustering and diversity.** Once we know which candidates
are relevant, we still don't want to just return the 200
*highest-scoring* ones, because in practice the top-scoring results tend
to be near-paraphrases of each other ("how do I close my account," "how
can I close my account," "I want to close my account" — three ways of
saying the exact same thing). The system groups similar utterances
together and deliberately spreads its picks across different groups, so
the final set covers different real ways people ask about the topic —
mobile app questions, fee questions, joint-account questions — not just
one phrasing repeated 200 times.

**Stage 4 — optional AI double-check.** The most expensive possible
step (an AI model call per item) is used last, on the smallest pile
(by default, at most 60-250 finalists), and only if the analyst opts in.
It's asked one narrow question per utterance — "would this utterance be
satisfied by the target content?" — not the more open-ended "what is this
about," because narrower questions get more consistent, cheaper answers.

---

## 4. Real problems found along the way

This is the part of the story that matters most, and it's presented
honestly: this is not a list of things that worked perfectly on the first
try. Building the benchmark and testing against it surfaced real bugs —
not just "needed more tuning" but genuine logic errors that produced
wrong results confidently. Each one below follows the same shape: what we
saw, why it was happening, and what changed. (A more clinical,
in-order-found version of this same log — the kind of running lab
notebook an engineer keeps while working — exists in the project's git
history and is summarized here in narrative form.)

### 4.1 — A single "trivially perfect" example outranked 200+ genuinely relevant ones

**The setup:** to keep the final results diverse, the system tries to
guarantee that every distinct sub-topic gets at least one representative
in the results, ranked by "how internally consistent is this group of
utterances." A group of just *one* utterance is, mathematically, perfectly
internally consistent — there's nothing else in the group to disagree
with it.

**What went wrong:** while testing a "customers wanting to invest in
stocks" query, a completely unrelated group — a single leftover utterance
about a totally different topic, sitting by itself because nothing else
resembled it closely enough to be grouped with it — got ranked *above*
a 222-utterance group that was genuinely, overwhelmingly about stock
investing. Why? Because "a group of one" scored as maximally
self-consistent, and the ranking step was (incorrectly) using
self-consistency as a proxy for *relevance to the query*, which are not
the same thing at all. A lonely, irrelevant utterance is trivially
"consistent with itself"; that says nothing about whether it belongs in
the results.

**The fix:** the ranking that decides which groups get a guaranteed slot
now uses *how relevant that group's members actually are to the query* —
not how tightly the group holds together internally. A large, genuinely
on-topic group now correctly outranks a lonely off-topic straggler.

**The broader lesson:** any system with a rule like "make sure every
subgroup gets represented" needs its own, independent way of judging
whether a subgroup deserves representation in the first place — otherwise
a subgroup that exists purely by mathematical accident (nothing else was
similar enough to join it) can game the rule.

### 4.2 — "Guaranteeing representation" needs a quality floor, not just a ranking

Fixing 4.1 helped, but didn't fully solve it: the ranking order improved,
but the system was still handing out a guaranteed slot to *every*
sub-group that survived earlier filtering, with no absolute bar for "is
this actually good enough to include at all." A weak, marginal group
could still win a slot just by being *less bad* than other weak groups.

**The fix:** a hard cutoff was added — below a certain relevance score, a
candidate simply cannot be selected, full stop, no matter how empty its
group's "guaranteed slot" is. Later stages of a pipeline like this should
get *stricter*, not just differently-ranked.

### 4.3 — Boilerplate phrasing quietly polluted the search

**What went wrong:** the analyst-input template this system's own
documentation recommends ("Customer wants information about closing
their savings account") shares generic words — *customer*, *wants*,
*information* — across literally every possible topic an analyst will
ever type. Those words are common enough in ordinary text that the
statistical search stage (BM25) gave real, if modest, credit for
matching them — meaning an utterance about a *completely different topic*
could score decently well purely because it happened to also contain the
word "customer" or "information," which carries zero actual topic signal.

**The fix:** a short list of these instruction-template words (customer,
wants, information, question, ask, help, guidance, and a few more) is now
explicitly excluded from the statistical search's vocabulary — not from
the *stored* text (nothing about the historical data itself is changed),
just from what the search step is allowed to treat as meaningful.

**The broader lesson:** the more *natural* an analyst's input phrasing
is encouraged to be, the more likely it is to accidentally share
generic connective words with unrelated content. A search system needs
to actively guard against this, not assume politely-written natural
language input is "clean" by default.

### 4.4 — A two-word search term silently became a one-word search term

**What went wrong:** to catch different word-endings ("close," "closed,"
"closing," "closes" all meaning roughly the same thing), the system
lightly trims word endings before building a search pattern. For a
*two-word* term like "green card," a bug caused the trimming logic to
only look at the *last word* — so "green card" silently turned into a
search for just "card," matching anything mentioning a card at all (a SIM
card, a credit card, a birthday card) regardless of "green" or
immigration. The word "stock market" had the identical latent bug
(would have degraded to matching bare "market").

**The fix:** multi-word search terms are no longer trimmed at all — they're
matched as an exact phrase instead, which is what they should have been
doing from the start. Only single, individual words get the word-ending
trimming treatment.

**The broader lesson:** a "smart" text-processing shortcut that's only
tested against single words can fail silently — not with an error, just
with a *worse, wrong* answer — the moment it meets multi-word input. This
is exactly the kind of bug a broad benchmark catches and a single
hand-checked example doesn't: the topic used for initial manual testing
happened to only involve single-word search terms.

### 4.5 — A score was used to "vouch for" itself

**What went wrong:** after fixing 4.4, one topic ("visa and immigration")
was *still* returning obviously wrong results — utterances about
completely unrelated things, like weightlifting advice and a geography
trivia question about a European royal house. Tracing individual results
found the cause: a safety check meant to require "at least some solid,
exact-match evidence, not just a vague semantic vibe" was accidentally
allowing the *statistical search score itself* to count as that
evidence. But that score had *already* been artificially inflated by
incidental word overlaps (see 4.3's cousin problem — a genuine example
utterance mentioning "UK" in passing was enough to nudge an unrelated
utterance about British royal history into looking plausible). Using a
number to justify trusting that same number is circular — it can never
actually catch anything.

**The fix:** the safety check was changed to only accept genuinely
independent evidence (an exact keyword hit, an exact phrase hit) as
"solid," explicitly excluding the statistical search score from
counting toward its own justification.

**Combined effect of 4.4 and 4.5:** before these two fixes, accuracy
across the nine benchmark topics ranged wildly — from completely broken
(zero correct results) on some topics to reasonably good on others.
After both fixes, accuracy became consistently strong (roughly 82-93%
correct) across every single one of the nine topics. This was the single
biggest quality jump in the whole project.

### 4.6 — The system's own selection logic was slower than the model it was calling

Somewhat embarrassingly: while measuring how long a full run took, a
large chunk of the time wasn't the AI model or the search index at all —
it was the *diversity-selection* step's own bookkeeping, written in a way
that re-scanned every remaining candidate, one at a time, in a slow
programming-language loop, once for every single item it picked. For a
large candidate pool and a large results budget, that added up to
hundreds of thousands of individual small steps.

**The fix:** the same logic was rewritten to do the same calculation
across *all* remaining candidates at once, using a numerical computing
library built for exactly this (rather than one-at-a-time in a loop).
Measured speedup on a synthetic test: from an estimated 1-3 seconds down
to about 0.01 seconds for the same selection task.

**The lesson, stated plainly:** the entire point of this project's
architecture is "don't waste expensive computation." That standard has
to apply to code written *for* the project too, not just the AI-model and
embedding calls it's trying to avoid overusing.

### 4.7 — A single fixed "good enough" number didn't work the same for every topic

**What went wrong:** a "precision" mode (meant to return a smaller,
extremely clean set of results, even at the cost of returning fewer than
requested) was, paradoxically, testing *worse* on accuracy than the
default mode — the opposite of what its name promised. The cause: a fixed
similarity cutoff, tuned by hand against one topic, worked well for that
topic but was simply *too strict* for others — for two of the nine
topics, it filtered out *everything except the analyst's own example
utterances*, meaning the system found zero new, useful examples for those
topics. Different topics turn out to have measurably different "natural"
ranges of how similar a genuinely-matching utterance's embedding tends to
be — there is no single similarity number that's correctly calibrated for
every possible topic and every possible embedding model.

**The fix:** instead of one fixed number, the cutoff is now *relative* —
"keep this topic's own strongest matches" (e.g. the top 20% by score,
for whatever range of scores this specific topic actually produced),
with a very low fixed number kept only as a backstop against total
nonsense. After the fix, "precision" mode correctly became the
*highest*-accuracy mode of the three presets, as its name always
promised.

**The lesson:** never calibrate a single hardcoded threshold against one
example and assume it generalizes. This is precisely the kind of mistake
a benchmark spanning multiple different topics catches, and a single
hand-checked example cannot — because the one topic used for hands-on
testing happened to be one where the hardcoded number was accidentally
fine.

### 4.8 — Testing at a bigger scale revealed a benchmark limitation, not a system flaw

Once the smaller-scale testing above looked solid, the same setup was
re-tested against a five-times-larger slice of the historical corpus, to
check whether the conclusions above still held at greater scale.

**What we saw:** the fraction of *known* correct answers the system could
find stayed essentially unchanged (a good sign — this is the number that
most directly tests the core "cheap search first" idea). But the
*accuracy* number dropped noticeably. Investigating individual "wrong"
results at the larger scale told a different story than "the system got
worse": several of the supposedly-wrong results were, on manual
inspection, obviously, unambiguously *correct* — real questions about the
right topic that simply weren't part of the small labeled answer key,
because the process that built that answer key had a hard cap on how many
candidates it ever reviewed. At a larger scale, a random sample of the
corpus pulls in proportionally more of this genuinely-relevant-but-never-
labeled content — so the system was finding real answers the answer key
itself didn't know about, and getting penalized for it.

**What this means, and what it doesn't:** this is a limitation of the
*evaluation setup* at scale, not of the retrieval architecture — the
metric that isn't vulnerable to this problem (how much of the *known*
answer key gets found) held steady. It's reported here in full rather
than smoothed over, because the honest conclusion is more useful than an
inflated one: a truly clean precision comparison at larger scale would
need a larger, independently-scaled answer key, which building was out of
scope for this validation pass.

---

## 5. From working prototype to a published package

Everything above happened inside a validation prototype that was tightly
coupled to its original environment: one specific local embedding model
loaded through one specific code path, one specific local AI model
reached through a Mac-only local-serving tool, and a historical corpus
read directly out of a database file left over from a *different* project
in the same codebase.

None of that is appropriate for a package other people are meant to
install and point at their own systems. Turning the validated
architecture into `fallback-curator` meant replacing every one of those
hardcoded pieces with a pluggable equivalent, without changing the
validated logic itself:

- **Embeddings**: any model available through the widely-used
  `sentence-transformers` library, or through raw `transformers` for
  finer control — configured by name, with your own extra options passed
  straight through to the library. See [MODELS.md](MODELS.md).
- **The AI verification step**: any server that speaks the same API
  shape OpenAI's own API uses — which includes OpenAI itself, but also
  Azure OpenAI, and several ways of running a model entirely on your own
  hardware for free (Ollama, vLLM, LM Studio, and others). See
  [MODELS.md](MODELS.md).
- **Where historical utterances come from**: a local file (the default,
  for trying things out immediately), a local database, BigQuery (the
  data platform the original spec assumed), or — through one
  general-purpose adapter — essentially any other SQL database
  (Postgres, MySQL, Snowflake, and more). Anything not covered by those
  is a ten-line custom adapter away. See [DATA_SOURCES.md](DATA_SOURCES.md).
- **A bundled example dataset**: a small, entirely made-up set of
  "financial company" fallback utterances (no real user data anywhere in
  this package), so the whole system runs end-to-end the moment it's
  installed, before you've connected anything of your own.

The underlying pipeline logic — the staged search-then-filter
architecture, the fixes described in section 4, the config presets — is
unchanged. What changed is that every external dependency it talks to is
now a name in a config file instead of a line of code.

---

## 6. Honest limitations

- **The benchmark has nine topics**, not the twenty-to-fifty a fully
  rigorous validation would use — it was inherited from prior, unrelated
  work rather than purpose-built, because it was available and honest
  (built independently of the technique it grades).
- **The ground-truth answer key is itself incomplete** (section 4.8) —
  treat published accuracy numbers as a *lower bound*, not an exact
  figure.
- **The BigQuery integration hasn't been run against a real BigQuery
  project** in this package's own development (see
  [DATA_SOURCES.md](DATA_SOURCES.md)) — it's implemented against the
  documented API and the original spec's own recommended query shape,
  but you should sanity-check it against your schema before trusting it
  on production data.
- **Clustering quality depends on how many candidates survive the earlier
  stages** — a very small candidate pool (a handful of utterances) will
  produce mostly singleton "clusters," which is expected, not a bug.
- **None of this replaces human review.** The system is explicitly
  designed to narrow millions of rows down to a short, evidence-backed
  list *for a person to review* — not to publish anything automatically.

---

## Glossary

**BM25** — A formula for scoring how well a document matches a search
query, based on how many of the query's words appear in it, how rare
those words are across the whole corpus (a word like "the" barely counts;
a word like "overdraft" counts a lot), and how long the document is. It's
decades old, doesn't need any AI model, and works well for straightforward
keyword-style search. Named after an early research system ("Best
Matching," 25th version tried).

**TF-IDF** ("term frequency — inverse document frequency") — A related,
slightly older idea: score a word highly in a document if it appears
often *there* but rarely *elsewhere* in the corpus. The building block
BM25 refines.

**Embedding** — See [section 1](#1-the-problem-in-plain-language) above.
A list of numbers representing the *meaning* of a piece of text, produced
by a machine-learning model, such that similar meanings produce similar
number-lists.

**Cosine similarity** — The standard way to compare two embeddings: a
score from -1 to 1 (in practice usually 0 to 1) measuring how closely two
number-lists point in the same "direction." Higher means more similar in
meaning. Called "cosine" because it's mathematically the cosine of the
angle between the two lists, treated as arrows in space.

**Semantic search** — Searching by *meaning* (via embeddings and cosine
similarity) rather than by matching literal words. Finds "I want to
cancel my subscription" as relevant to a search for "how to stop paying
for this service," even though the two share almost no words.

**Lexical search** — The opposite: searching by matching actual words/
characters (keyword search, BM25, fuzzy matching for typos). Cheap, fast,
doesn't need a model — but misses paraphrases that use entirely different
words for the same idea.

**Fuzzy matching** — Matching text that's *almost* the same, tolerating
small differences — mainly used here to catch misspellings ("savngs
acount" still matching "savings account").

**Clustering** — Automatically grouping similar items together without
being told in advance how many groups there should be or what they
represent. This project uses an algorithm called HDBSCAN, which is
specifically good at handling groups of very different sizes and
correctly leaving genuinely unique items ungrouped ("noise") rather than
forcing them into an ill-fitting group.

**Cohesion** (as used in this project) — How strongly a given utterance
belongs to the analyst's requested topic. High cohesion = clearly
on-topic.

**Separation** (as used in this project) — How much *new* information a
given utterance adds compared to what's already been selected. An
utterance that's a near-exact rephrasing of one already picked has low
separation, even if its cohesion is high — the system wants BOTH high
cohesion and enough separation, per item, not just a pile of the single
highest-cohesion items (which tend to be near-duplicates of each other).

**Precision** and **Recall** — See [section 2](#the-two-numbers-that-matter)
above. Precision = "of what you got back, how much was right." Recall =
"of everything that was right, how much did you get back."

**LLM** (Large Language Model) — The kind of AI model behind ChatGPT and
similar tools: given text, it produces more text, and can be asked to
follow instructions, answer yes/no questions, or produce structured
output like JSON. Used in this project only as a final, optional,
narrowly-scoped double-check on a small shortlist — not for search itself.

**OpenAI-compatible API** — A now-common web API "shape" (originally
OpenAI's own API for talking to their models) that many other AI-serving
tools have adopted, specifically so software written against one of them
works against all of them with just a change of address (`base_url`).
This project's AI-verification step is written against this shape, which
is why it can point at OpenAI itself, or at several ways of running a
model on your own computer for free, without any code changes.

**Ground truth** / **benchmark** — A set of examples with known-correct
labels, built independently of the system being tested, used to measure
(not guess at) how well that system actually performs.

**Diversity** (as a design goal) — Making sure a final result set covers
genuinely different angles on a topic (mobile app questions, fee
questions, eligibility questions, ...) rather than 200 near-identical
copies of the highest-scoring single phrasing.

**Candidate pool / candidate set** — The (much smaller) group of items
still under consideration at a given stage of the pipeline, after
earlier, cheaper stages have already ruled out the vast majority of the
full corpus.

**Verification** (as used in this project) — The final, optional,
AI-model-powered double-check applied only to the small shortlist that
survives every earlier, cheaper stage — never the full corpus.
