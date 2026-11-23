"""Build the demo corpus: invented tech-news articles with known, injected shifts.

Every company, product, place and event here is made up. Ten themes run through 65 weeks from
Monday 2024-01-01; each theme draws its articles from sentence templates of its current phase.
The injected shifts listed in `events.yaml` are a new phase of a theme (a change of subject or
framing), a burst of articles (a volume spike), a theme that starts (a birth) and one that stops
(a death). A few one-off articles a week cover nothing in particular.

The articles are embedded once with BAAI/bge-small-en-v1.5 at its pinned revision and written,
text and embeddings, to `corpus.parquet`, so the demo needs neither the model nor a download.
Rebuild it with:

    uv run --extra embeddings python demo/build_fixture.py
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from narrative_drift.cleaning import clean_text
from narrative_drift.embed import PINNED_REVISIONS, SentenceTransformerEncoder, embedding_text
from narrative_drift.ingest import title_key

MODEL = "BAAI/bge-small-en-v1.5"
TITLE_ATTEMPTS = 50
MAX_TOKENS = 512
SEED = 2024
FIRST_WEEK = datetime(2024, 1, 1, tzinfo=UTC)
WEEKS = 65
OUTPUT = Path(__file__).parent / "corpus.parquet"


@dataclass(frozen=True)
class Phase:
    """Articles per week from `start` to `end` (week numbers, end exclusive), and their text."""

    start: int
    end: int
    rate: int
    titles: tuple[str, ...]
    sentences: tuple[str, ...]


@dataclass(frozen=True)
class Theme:
    category: str
    slots: dict[str, tuple[str, ...]]
    phases: tuple[Phase, ...]


AI_LAUNCH_TITLES = (
    "Lumora Labs releases {model} with a {n}-page context window",
    "Lumora Assist adds a coding mode as {customer} signs up {n} developers",
    "{customer} rolls out Lumora Assist to {n} thousand staff",
    "Lumora Labs cuts API prices for {model} by {pct}%",
    "{model} beats Parallax AI on {n} benchmarks, Lumora Labs says",
    "Lumora Assist reaches {n} million weekly users after {model} launch",
    "Lumora Labs raises at a {amount} billion dollar valuation, opens {city} office",
)
AI_LAUNCH = (
    "Lumora Labs released {model}, the newest version of the language model behind its "
    "Lumora Assist chatbot.",
    "The startup says {model} scores higher than Parallax AI on reasoning and coding benchmarks.",
    "Developers can call the model through the Lumora API at a lower price per token.",
    "The context window now holds about {n} pages of text, enough for a long contract.",
    "Enterprise customers such as {customer} use the assistant to draft emails and summarise "
    "meetings.",
    "Lumora Labs raised a new funding round that values it at {amount} billion dollars.",
    "A new coding mode writes and reviews software inside the developer's editor.",
    "The chatbot gained {n} million weekly users since its last model release.",
    "Rival Parallax AI answered with its own model update a week later.",
    "Lumora Labs plans to open a research office in {city}.",
    "The model also reads images and spreadsheets, a feature enterprise buyers asked for.",
    "Benchmarks published by the company could not be independently checked.",
)
AI_SCRUTINY_TITLES = (
    "{n} authors sue Lumora Labs over training data",
    "Regulators in {city} open an inquiry into Lumora Assist",
    "{publisher} files a copyright lawsuit against Lumora Labs",
    "Lawmakers give Lumora Labs {n} days to explain {model} safety tests",
    "Lumora Labs pauses {model} voice feature after {n} safety complaints",
    "Lumora Labs safety report leaves out {model} evaluations, critics say",
    "{customer} asks Lumora Labs for copyright guarantees as lawsuits mount",
)
AI_SCRUTINY = (
    "A group of authors filed a lawsuit claiming Lumora Labs trained its models on their books "
    "without permission.",
    "{publisher} joined the copyright case and asked the court to stop the use of its archive.",
    "Regulators in {city} opened an inquiry into how Lumora Assist handles personal data.",
    "Lawmakers asked the company to explain its safety testing before each model release.",
    "Lumora Labs said its training data was lawfully collected and that it will fight the lawsuit.",
    "Former employees signed a letter warning that safety reviews were rushed.",
    "The company paused its voice feature after complaints that it imitated real people.",
    "A hearing on the copyright claims is scheduled for later this year.",
    "Critics argue the safety report leaves out how the model was evaluated.",
    "The inquiry could lead to fines if the regulator finds a breach of privacy law.",
    "Lumora Labs hired a former regulator to lead its new policy team.",
    "Enterprise customers asked for written guarantees about copyright liability.",
)

EV_BASE_TITLES = (
    "Voltaric Motors delivers {n} thousand Arc sedans, up {pct}%",
    "Voltaric picks {city} for a {amount} billion dollar battery plant",
    "Voltaric expands its fast-charging network to {n} stations in {city}",
    "Voltaric cuts the price of the Arc sedan by {pct}%",
    "Voltaric shows a {range}-kilometre electric hatchback in {city}",
)
EV_BASE = (
    "Voltaric Motors delivered {n} thousand Arc sedans last quarter, ahead of analyst estimates.",
    "The electric carmaker is building a battery plant in {city} to cut cell costs.",
    "Its fast-charging network now covers {n} stations along major highways.",
    "A price cut of {pct}% on the Arc sedan aims to win buyers from petrol cars.",
    "The new hatchback has a range of about {range} kilometres on one charge.",
    "Voltaric sources lithium from a supplier in {city} under a long-term contract.",
    "Battery costs fell enough for the company to report a profit on each car.",
    "Rival carmakers are adopting the Voltaric charging plug for their own electric vehicles.",
    "The company expects deliveries to grow by {pct}% next year.",
    "Software updates over the air added a new driver-assistance mode.",
)
EV_RECALL_TITLES = (
    "Voltaric recalls {n} thousand Arc sedans over battery fires",
    "Regulators in {city} investigate {n} battery fires in Voltaric cars",
    "Voltaric tells {n} thousand owners to park outdoors after battery fires",
    "Voltaric shares fall {pct}% after a battery recall",
)
EV_RECALL = (
    "Voltaric Motors recalled {n} thousand Arc sedans after several battery fires while charging.",
    "Safety regulators opened an investigation into the battery cells used in the recalled cars.",
    "Owners were told to park outdoors and to limit charging to {pct}% until a fix is ready.",
    "The fires were traced to a defect in cells made at the {city} battery plant.",
    "Voltaric shares fell {pct}% on the day the recall was announced.",
    "The company will replace the battery modules at no cost to owners.",
    "Insurers asked for details on the fire risk of the affected sedans.",
    "The recall is the largest in the company's history.",
)

CHIP_TITLES = (
    "Halcyra Semiconductor raises foundry capacity by {pct}% at its {city} fab",
    "Halcyra ships a record {n} thousand wafers from {city}",
    "Halcyra moves its 2-nanometer process into production at {pct}% yield",
    "Export licences delay {pct}% of Halcyra's chip sales to {city}",
    "Halcyra signs a {amount} billion dollar supply deal with {customer}",
)
CHIP = (
    "Halcyra Semiconductor shipped a record number of wafers from its {city} fab.",
    "Its 2-nanometer process improved yield to about {pct}% this quarter.",
    "Demand for accelerator chips from data centres keeps the foundry fully booked.",
    "New export licence rules delay shipments of advanced chips to some customers.",
    "Halcyra plans to spend {amount} billion dollars on new lithography machines.",
    "{customer} signed a long-term supply agreement for custom processors.",
    "Packaging capacity, not wafer output, is now the bottleneck for advanced chips.",
    "The foundry raised prices for its most advanced process node.",
    "Halcyra expects capital spending to stay high through next year.",
    "Analysts say chip supply should catch up with demand by the end of the year.",
)

SPACE_TITLES = (
    "Skyvane Launch lands its reusable booster for the {ordinal} time",
    "Skyvane puts {n} satellites into orbit from {city}",
    "Skyvane wins a {amount} million dollar launch contract from {customer}",
    "Skyvane tests its heavy rocket engine for {n} seconds",
    "Skyvane delays its {ordinal} launch of the year over weather",
)
SPACE = (
    "Skyvane Launch put {n} satellites into low Earth orbit from its coastal launch pad.",
    "The reusable booster landed on a drone ship for the {ordinal} time.",
    "{customer} booked a payload slot on the heavy rocket for next year.",
    "An engine test for the heavy rocket ran for the full planned duration.",
    "The company aims to launch every {n} days by the end of the year.",
    "Bad weather at the launch site delayed the mission by two days.",
    "Skyvane's broadband satellites now serve customers in {n} countries.",
    "Launch prices per kilogram keep falling as boosters fly again.",
    "The upper stage will be recovered on a later mission, the company said.",
)

EXCHANGE_TITLES = (
    "Corvexa Exchange lists {n} new tokens",
    "Corvexa trading volume rises to {amount} billion dollars",
    "Corvexa staking product pays {pct}% to retail investors",
    "Corvexa opens an office in {city} with {n} staff",
    "Corvexa stablecoin passes {amount} billion dollars in circulation",
)
EXCHANGE = (
    "Corvexa Exchange listed {n} new tokens as crypto trading picked up.",
    "Daily trading volume on the exchange reached {amount} billion dollars.",
    "A new staking product pays retail investors a yield on deposited tokens.",
    "The exchange opened an office in {city} to court institutional traders.",
    "Its stablecoin is backed by cash and short-term bonds, the company says.",
    "Corvexa sponsors a football league to reach new customers.",
    "Token prices rose {pct}% over the month, lifting exchange revenue.",
    "The exchange's own token is used to cut trading fees.",
    "Corvexa claims {n} million registered customers worldwide.",
)
EXCHANGE_COLLAPSE_TITLES = (
    "Corvexa Exchange halts withdrawals for {n} million customers",
    "Corvexa files for bankruptcy with a {amount} billion dollar hole",
    "Customers in {city} fear losses as Corvexa collapses",
    "Prosecutors investigate {amount} billion dollars missing from Corvexa",
    "Corvexa stablecoin falls to {pct} cents",
)
EXCHANGE_COLLAPSE = (
    "Corvexa Exchange halted customer withdrawals after a run on deposits.",
    "The exchange filed for bankruptcy protection, listing a shortfall of {amount} billion "
    "dollars.",
    "Customers say they cannot reach their funds or anyone at the company.",
    "Prosecutors are investigating whether customer deposits were moved to a trading affiliate.",
    "Its stablecoin lost its peg and traded at {pct} cents on the dollar.",
    "The founder resigned as chief executive and a restructuring officer took over.",
    "Rival exchanges saw record outflows as traders moved coins to their own wallets.",
    "The collapse wiped out the value of the exchange's own token.",
)
EXCHANGE_BANKRUPTCY_TITLES = (
    "Corvexa creditors in {city} push for faster repayment",
    "Court approves sale of {n} Corvexa assets",
    "Corvexa liquidators trace {amount} billion dollars of customer funds",
    "{n} former Corvexa executives charged with fraud",
    "Corvexa customers may recover {pct}% of deposits",
)
EXCHANGE_BANKRUPTCY = (
    "The bankruptcy court approved the sale of Corvexa's remaining assets.",
    "Creditors pushed the liquidators to repay customers in cash rather than tokens.",
    "Liquidators traced {amount} billion dollars of customer funds moved before the collapse.",
    "Two former Corvexa executives were charged with fraud and pleaded not guilty.",
    "Customers may recover about {pct}% of their deposits, the liquidators estimate.",
    "The case prompted lawmakers to draft rules for keeping customer funds separate.",
    "A judge set a date for the fraud trial of the exchange's founder.",
    "The liquidators sued the trading affiliate to claw back transfers.",
)

CARBON_TITLES = (
    "Terrawick Carbon opens a {n} thousand tonne direct air capture plant in {city}",
    "Terrawick sells {n} thousand tonnes of carbon removal to {customer}",
    "Terrawick sorbent could cut capture costs by {pct}% in {city}",
    "Terrawick raises {amount} million dollars for {n} carbon removal plants",
)
CARBON = (
    "Terrawick Carbon's direct air capture plant pulls carbon dioxide from the air with fans "
    "and a sorbent.",
    "{customer} bought carbon removal credits for {n} thousand tonnes.",
    "The captured carbon is stored underground in basalt rock.",
    "A cheaper sorbent could cut the cost per tonne by {pct}%.",
    "The plant runs on geothermal power to keep its own emissions low.",
    "Terrawick raised {amount} million dollars from climate investors.",
    "Critics say carbon removal is still too expensive to matter at scale.",
    "Each tonne of removal is checked by an independent verifier before a credit is issued.",
)

SECURITY_TITLES = (
    "Sentigrid Security tracks a ransomware gang behind {n} hospital attacks in {city}",
    "Sentigrid patches an endpoint agent flaw affecting {pct}% of installs",
    "{n} hospitals in {city} hit by ransomware, Sentigrid says",
    "Sentigrid buys a cloud security startup for {amount} million dollars",
    "Sentigrid warns of {n} thousand phishing emails imitating {customer}",
)
SECURITY = (
    "Sentigrid Security researchers tracked a ransomware gang that targets hospitals.",
    "The endpoint agent detects intrusions on laptops and servers.",
    "A patch fixed a flaw that let attackers bypass the agent's protection.",
    "Ransomware attacks on hospitals in {city} disrupted appointments for a week.",
    "Sentigrid bought a cloud security startup for {amount} million dollars.",
    "Phishing emails imitated {customer} to steal passwords.",
    "The company's threat report counts {n} breaches in the last quarter.",
    "Attackers increasingly steal data before encrypting it.",
)
SECURITY_OUTAGE_TITLES = (
    "Faulty Sentigrid update crashes {n} million computers",
    "Airlines in {city} ground flights after Sentigrid outage",
    "Sentigrid apologises as outage costs reach {amount} billion dollars",
    "Hospitals and banks in {city} recover from the Sentigrid outage",
    "Sentigrid shares drop {pct}% after global outage",
)
SECURITY_OUTAGE = (
    "A faulty Sentigrid update crashed millions of office computers worldwide.",
    "Airlines grounded flights as check-in systems failed after the update.",
    "Hospitals and banks in {city} reverted to paper while their computers rebooted.",
    "Sentigrid apologised and published a fix that must be applied by hand.",
    "The crashed machines showed a blue screen and restarted in a loop.",
    "Insurers estimate the outage cost customers {amount} billion dollars.",
    "Sentigrid shares fell {pct}% as customers weighed claims against the company.",
    "The outage was caused by a bad content update, not by an attack.",
)

QUANTUM_TITLES = (
    "Qubitarc unveils a {n}-qubit quantum processor in {city}",
    "Qubitarc error correction keeps a logical qubit stable {n} times longer",
    "Qubitarc raises {amount} million dollars for {n}-qubit quantum computers",
    "Qubitarc opens its quantum computer to {n} cloud customers in {city}",
)
QUANTUM = (
    "Qubitarc, a new quantum computing startup, unveiled a processor with {n} qubits.",
    "Its error correction scheme kept a logical qubit stable for longer than before.",
    "The superconducting chip runs inside a cryogenic refrigerator near absolute zero.",
    "Qubitarc raised {amount} million dollars from deep-tech investors.",
    "Cloud customers can now run quantum circuits on the machine.",
    "The company targets chemistry simulation as its first commercial use.",
    "Researchers say useful quantum advantage is still years away.",
    "Qubitarc was founded by physicists from a university lab in {city}.",
)

SOCIAL_TITLES = (
    "Chirpline creators earn {amount} million dollars from {n} thousand subscriptions",
    "Chirpline reaches {n} million daily users, up {pct}%",
    "Chirpline removes {n} thousand spam accounts under new moderation rules",
    "Chirpline tests a video feed with {n} thousand users in {city}",
)
SOCIAL = (
    "Chirpline lets creators charge followers a monthly subscription.",
    "The short-post app reached {n} million daily active users.",
    "New moderation rules target spam accounts and coordinated harassment.",
    "Advertisers returned after the app tightened its brand-safety controls.",
    "A video feed is being tested with users in {city}.",
    "Chirpline's recommendation algorithm now favours posts from accounts people follow.",
    "Creators earned {amount} million dollars on the platform last quarter.",
)

WEARABLE_TITLES = (
    "Pulsora smartwatch adds blood oxygen sensing and {n}-day battery",
    "Pulsora ring tracks sleep for {n} dollars a month in {city}",
    "Pulsora sells {n} hundred thousand wearables, up {pct}%",
    "Insurers in {city} reward Pulsora step counts with {pct}% discounts",
)
WEARABLE = (
    "Pulsora's new smartwatch measures blood oxygen and heart rate.",
    "The sleep-tracking ring estimates sleep stages from movement and pulse.",
    "A fitness subscription offers guided workouts for {n} dollars a month.",
    "Regulators cleared the watch's heart rhythm alert for irregular beats.",
    "Battery life reaches {n} days between charges.",
    "Pulsora sold {n} hundred thousand wearables in the holiday quarter.",
    "Health insurers in {city} offer discounts to customers who share step counts.",
)

ONE_OFF_TITLES = (
    "{startup} raises {amount} million dollars for {field}",
    "{startup} launches an app for {field} in {city}",
    "{startup} cuts {pct}% of its staff",
    "{startup} hires a new chief executive to grow {field}",
)
ONE_OFF = (
    "{startup}, a young company working on {field}, raised {amount} million dollars.",
    "The founders previously worked at a large software company.",
    "The product is free for small teams and paid for larger ones.",
    "The company has {n} employees and plans to double its staff.",
    "Its first customers are in {city}.",
    "Investors say {field} is an overlooked market.",
)

GENERIC = (
    "The company declined to comment on its plans.",
    "Analysts expect more details at the next earnings call.",
    "A spokesperson confirmed the figures in an email.",
    "Shares moved little in early trading.",
    "The announcement came at an industry conference in {city}.",
    "Competitors are expected to respond within weeks.",
)

COMMON_SLOTS = {
    "city": ("Port Alder", "Northbay", "Eastmere", "Kelvin Bay", "Riverton", "Ashford Vale"),
    "n": tuple(str(n) for n in range(2, 60)),
    "pct": tuple(str(n) for n in range(3, 40)),
    "amount": tuple(str(n) for n in range(2, 30)),
    "ordinal": ("tenth", "twelfth", "fifteenth", "twentieth", "thirtieth"),
    "range": tuple(str(n) for n in range(300, 700, 10)),
}
CUSTOMERS = ("Brightwell Bank", "Orchard Retail", "Meridian Health", "Copperleaf Airlines")

# Week numbers count from Monday 2024-01-01. Shifts come after week 36, once the warm-up of the
# topic model (its first 2,000 articles) is behind.
THEMES = {
    "assistants": Theme(
        "AI",
        {
            "model": ("Lumora 3", "Lumora 3.5", "Lumora 4"),
            "customer": CUSTOMERS,
            "publisher": ("Harbor Press", "Lantern Books", "the Northbay Herald"),
        },
        (
            Phase(0, 40, 9, AI_LAUNCH_TITLES, AI_LAUNCH),
            Phase(40, WEEKS, 9, AI_SCRUTINY_TITLES, AI_SCRUTINY),
        ),
    ),
    "vehicles": Theme(
        "Transportation",
        {},
        (
            Phase(0, WEEKS, 7, EV_BASE_TITLES, EV_BASE),
            Phase(38, 39, 18, EV_RECALL_TITLES, EV_RECALL),
            Phase(39, 40, 6, EV_RECALL_TITLES, EV_RECALL),
        ),
    ),
    "chips": Theme("Hardware", {"customer": CUSTOMERS}, (Phase(0, WEEKS, 7, CHIP_TITLES, CHIP),)),
    "space": Theme("Space", {"customer": CUSTOMERS}, (Phase(0, 44, 6, SPACE_TITLES, SPACE),)),
    "exchange": Theme(
        "Crypto",
        {},
        (
            Phase(0, 46, 6, EXCHANGE_TITLES, EXCHANGE),
            Phase(46, 47, 20, EXCHANGE_COLLAPSE_TITLES, EXCHANGE_COLLAPSE),
            Phase(47, 48, 12, EXCHANGE_COLLAPSE_TITLES, EXCHANGE_COLLAPSE),
            Phase(48, WEEKS, 6, EXCHANGE_BANKRUPTCY_TITLES, EXCHANGE_BANKRUPTCY),
        ),
    ),
    "carbon": Theme(
        "Climate", {"customer": CUSTOMERS}, (Phase(0, WEEKS, 5, CARBON_TITLES, CARBON),)
    ),
    "security": Theme(
        "Security",
        {"customer": CUSTOMERS},
        (
            Phase(0, WEEKS, 6, SECURITY_TITLES, SECURITY),
            Phase(52, 53, 22, SECURITY_OUTAGE_TITLES, SECURITY_OUTAGE),
            Phase(53, 54, 8, SECURITY_OUTAGE_TITLES, SECURITY_OUTAGE),
        ),
    ),
    "quantum": Theme("Hardware", {}, (Phase(42, WEEKS, 7, QUANTUM_TITLES, QUANTUM),)),
    "social": Theme("Social", {}, (Phase(0, WEEKS, 6, SOCIAL_TITLES, SOCIAL),)),
    "wearables": Theme("Gadgets", {}, (Phase(0, WEEKS, 5, WEARABLE_TITLES, WEARABLE),)),
    "one-off": Theme(
        "Startups",
        {
            "startup": ("Fernbyte", "Quillstack", "Tidepool Labs", "Nimbleroot", "Glasswing AI"),
            "field": ("payroll software", "farm robots", "legal search", "pet insurance"),
        },
        (Phase(0, WEEKS, 3, ONE_OFF_TITLES, ONE_OFF),),
    ),
}


def _fill(template: str, slots: dict[str, tuple[str, ...]], rng: np.random.Generator) -> str:
    values = {name: str(rng.choice(options)) for name, options in slots.items()}
    return template.format(**values)


def _title(phase: Phase, slots: dict[str, tuple[str, ...]], rng: np.random.Generator) -> str:
    return _fill(str(rng.choice(phase.titles)), slots, rng)


def _article(
    theme_name: str,
    theme: Theme,
    phase: Phase,
    week: int,
    n: int,
    titles: set[str],
    rng: np.random.Generator,
) -> dict[str, object] | None:
    """An article, or None when no unused title turns up: ingestion drops repeated titles."""
    slots = COMMON_SLOTS | theme.slots
    for _ in range(TITLE_ATTEMPTS):
        title = _title(phase, slots, rng)
        if title_key(title) not in titles:
            titles.add(title_key(title))
            break
    else:
        return None
    count = min(len(phase.sentences), int(rng.integers(5, 8)))
    sentences = [_fill(s, slots, rng) for s in rng.choice(phase.sentences, count, replace=False)]
    sentences.insert(int(rng.integers(1, count + 1)), _fill(str(rng.choice(GENERIC)), slots, rng))
    paragraphs = [" ".join(sentences[i : i + 3]) for i in range(0, len(sentences), 3)]
    published = FIRST_WEEK + timedelta(weeks=week, minutes=int(rng.integers(0, 7 * 24 * 60)))
    return {
        "url": f"https://news.example/{published:%Y/%m/%d}/{theme_name}-{n}",
        "title": title,
        "description": sentences[0],
        "published_at": published,
        "categories": [theme.category],
        "body": "\n\n".join(paragraphs),
    }


def build_articles() -> list[dict[str, object]]:
    rng = np.random.default_rng(SEED)
    articles: list[dict[str, object]] = []
    titles: set[str] = set()
    for week in range(WEEKS):
        for theme_name, theme in THEMES.items():
            for phase in theme.phases:
                if phase.start <= week < phase.end:
                    # Some weekly variation around the rate, as in a real news stream.
                    for _ in range(int(rng.poisson(phase.rate))):
                        article = _article(
                            theme_name, theme, phase, week, len(articles), titles, rng
                        )
                        if article is not None:
                            articles.append(article)
    return sorted(articles, key=lambda article: article["published_at"])


def main() -> None:
    articles = build_articles()
    encoder = SentenceTransformerEncoder(MODEL, PINNED_REVISIONS[MODEL], MAX_TOKENS)
    texts = [embedding_text(a["title"], clean_text(a["body"])) for a in articles]
    vectors = encoder.encode(texts).astype(np.float16)
    table = pa.table(
        {
            "url": [a["url"] for a in articles],
            "title": [a["title"] for a in articles],
            "description": [a["description"] for a in articles],
            "published_at": pa.array(
                [a["published_at"] for a in articles], pa.timestamp("s", "UTC")
            ),
            "categories": [a["categories"] for a in articles],
            "body": [a["body"] for a in articles],
            "embedding": pa.array(list(vectors), pa.list_(pa.float16())),
        },
        metadata={"embedding_model": MODEL, "embedding_revision": PINNED_REVISIONS[MODEL]},
    )
    pq.write_table(table, OUTPUT, compression="zstd")
    print(f"wrote {len(articles)} articles to {OUTPUT}")


if __name__ == "__main__":
    main()
