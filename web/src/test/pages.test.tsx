import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import * as fixtures from "./fixtures";
import { mockApi, normalise, renderAt } from "./render";

const base = { "/runs": fixtures.runs };
const topicIndex = {
  "/runs/default/topic-index?keywords=0&limit=200&offset=0": fixtures.page(fixtures.topicIndex),
};
const timelineRoutes = {
  ...base,
  "/runs/default/summary": fixtures.runSummary,
  "/runs/default/summary?since=2024-01-27&until=2024-01-27": fixtures.daySummary,
  "/shifts?run=default&since=2024-01-01&until=2024-01-28&order=desc&limit=200&offset=0":
    fixtures.page(fixtures.shifts),
  "/user-topics?limit=200": fixtures.page([]),
  "/user-topic-shifts?run=default&since=2024-01-01&until=2024-01-28&order=desc&limit=200&offset=0":
    fixtures.page([]),
};

/** Wait until the API was asked for `path`, in any parameter order. */
function expectRequested(requests: string[], path: string) {
  return waitFor(() => expect(requests).toContain(normalise(path)));
}

describe("navigation", () => {
  it("opens the timeline of the default run with the sections in the main navigation", async () => {
    mockApi(timelineRoutes);
    renderAt("/");

    expect(await screen.findByRole("heading", { level: 1, name: "Timeline" })).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Main" });
    const links = within(nav).getAllByRole("link");
    expect(links.map((link) => link.textContent)).toEqual([
      "Timeline",
      "Briefing",
      "Shifts",
      "Topics",
      "Your topics",
      "Articles",
      "Analyst",
    ]);
    expect(within(nav).getByRole("link", { name: "Timeline" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    expect(within(nav).getByRole("link", { name: "Analyst" })).toHaveAttribute(
      "href",
      "/runs/default/analyst",
    );
  });

  it("keeps earlier article and system paths working inside the current run", async () => {
    mockApi({
      ...base,
      "/runs/default/diagnostics": fixtures.runDiagnostics,
      "/system/llm-usage": fixtures.llmUsage,
    });
    renderAt("/system");

    expect(
      await screen.findByRole("heading", { level: 1, name: "Analyst dashboard" }),
    ).toBeInTheDocument();
  });

  it("reports an unknown path", async () => {
    mockApi(base);
    renderAt("/nowhere");

    expect(await screen.findByText(/not found/i)).toBeInTheDocument();
  });
});

describe("timeline", () => {
  it("summarises the newest day and links its topics and outliers to the articles", async () => {
    mockApi(timelineRoutes);
    renderAt("/runs/default/timeline");

    const summary = (await screen.findByRole("heading", { name: "Period summary" })).closest(
      "section",
    )!;
    expect(
      await within(summary).findByText("9 articles in 2 topics in this period."),
    ).toBeInTheDocument();
    expect(within(summary).getByLabelText("Day")).toHaveValue("2024-01-27");
    const frequency = within(summary).getByRole("list", { name: "Topic frequency" });
    expect(
      within(frequency)
        .getAllByRole("button")
        .map((b) => b.textContent),
    ).toEqual(["Solar panel recycling5", "Topic 72"]);

    await userEvent.click(within(frequency).getByRole("button", { name: /Topic 7/ }));
    expect(
      await screen.findByRole("heading", { level: 1, name: "All articles" }),
    ).toBeInTheDocument();
  });

  it("switches the summary to calendar weeks", async () => {
    const { requests } = mockApi({
      ...timelineRoutes,
      "/runs/default/summary?since=2024-01-22&until=2024-01-28": fixtures.daySummary,
    });
    renderAt("/runs/default/timeline");

    await userEvent.click(await screen.findByRole("button", { name: "Weekly" }));
    expect(await screen.findByLabelText("Calendar week")).toHaveValue("2024-W04");
    await expectRequested(requests, "/runs/default/summary?since=2024-01-22&until=2024-01-28");
    expect(await screen.findByText(/Week 4 · 22 Jan to 28 Jan 2024/)).toBeInTheDocument();
  });

  it("lists the shifts of the chosen period on a strip and as cards", async () => {
    const { requests } = mockApi({
      ...timelineRoutes,
      "/shifts?run=default&since=2024-01-22&until=2024-01-28&order=desc&limit=200&offset=0":
        fixtures.page([]),
      "/user-topic-shifts?run=default&since=2024-01-22&until=2024-01-28&order=desc&limit=200&offset=0":
        fixtures.page([]),
    });
    renderAt("/runs/default/timeline");

    const counters = await screen.findByRole("list", { name: "Shifts by type" });
    expect(counters).toHaveTextContent("2 shifts");
    expect(counters).toHaveTextContent("1 Drift");
    expect(counters).toHaveTextContent("1 Birth");
    expect(screen.getByRole("button", { name: "Year" })).toHaveAttribute("aria-pressed", "true");

    const strip = screen.getByRole("list", { name: "Shifts in time order" });
    const markers = within(strip).getAllByRole("button");
    expect(markers[0]).toHaveAccessibleName("Birth of Solar panel recycling on 1 Jan 2024");
    expect(markers[1]).toHaveAccessibleName("Drift of Solar panel recycling on 15 Jan 2024");

    const cards = screen.getByRole("list", { name: "Shift cards" });
    const first = within(cards).getAllByRole("link")[0]!;
    expect(first).toHaveAttribute("href", "/runs/default/shifts/11");
    expect(first).toHaveTextContent("Coverage moved from subsidies to storage.");
    expect(first).toHaveTextContent("Narrative shift");

    await userEvent.click(markers[1]!);
    await waitFor(() => expect(first).toHaveClass("highlighted"));

    await userEvent.click(screen.getByRole("button", { name: /Shifts as cards/ }));
    expect(screen.queryByRole("list", { name: "Shift cards" })).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Week" }));
    await expectRequested(
      requests,
      "/shifts?run=default&since=2024-01-22&until=2024-01-28&order=desc&limit=200&offset=0",
    );
    expect(await screen.findByText("No shifts match the chosen period.")).toBeInTheDocument();
  });
});

describe("shift list", () => {
  const list = "/shifts?run=default&order=desc&limit=20&offset=0";

  it("lists shifts as cards and filters them by type, interpretation and text", async () => {
    const { requests } = mockApi({
      ...base,
      ...topicIndex,
      [list]: fixtures.page(fixtures.shifts),
      "/shifts?run=default&type=drift&order=desc&limit=20&offset=0": fixtures.page([
        fixtures.shiftSummary,
      ]),
      "/shifts?run=default&type=drift&classification=narrative_shift&order=desc&limit=20&offset=0":
        fixtures.page([fixtures.shiftSummary]),
      "/shifts?run=default&q=storage&type=drift&classification=narrative_shift&order=desc&limit=20&offset=0":
        fixtures.page([]),
    });
    renderAt("/runs/default/shifts");

    expect(await screen.findByText("2 shifts")).toBeInTheDocument();
    const cards = screen.getByRole("list", { name: "Shifts" });
    const links = within(cards).getAllByRole("link");
    expect(links).toHaveLength(2);
    expect(links[1]).toHaveTextContent("No interpretation");

    await userEvent.click(screen.getByRole("button", { name: "Drift" }));
    await expectRequested(requests, "/shifts?run=default&type=drift&order=desc&limit=20&offset=0");
    await userEvent.click(screen.getByRole("button", { name: "Narrative shift" }));
    await userEvent.type(screen.getByRole("searchbox"), "storage");

    expect(await screen.findByText("No shifts found")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Show all shifts" }));
    await waitFor(() =>
      expect(screen.getAllByRole("link", { name: /Solar panel recycling/ })).toHaveLength(2),
    );
  });

  it("pages through long lists by number", async () => {
    const { requests } = mockApi({
      ...base,
      ...topicIndex,
      [list]: fixtures.page(fixtures.shifts, 45),
      "/shifts?run=default&order=desc&limit=20&offset=40": fixtures.page(fixtures.shifts, 45),
    });
    renderAt("/runs/default/shifts");

    const pages = await screen.findByRole("navigation", { name: "Pages" });
    await userEvent.click(within(pages).getByRole("button", { name: "Page 3" }));
    await expectRequested(requests, "/shifts?run=default&order=desc&limit=20&offset=40");
  });
});

describe("shift detail", () => {
  it("shows the narrative before and after, the assessment, key figures and articles", async () => {
    mockApi({ ...base, "/shifts/11": fixtures.shiftDetail });
    renderAt("/runs/default/shifts/11");

    const title = await screen.findByRole("heading", { level: 1 });
    expect(within(title).getByRole("link", { name: "Solar panel recycling" })).toHaveAttribute(
      "href",
      "/runs/default/topics/3",
    );
    expect(screen.getByText("15 January 2024 to 22 January 2024")).toBeInTheDocument();
    expect(screen.getByText("Articles discussed recycling subsidies.")).toBeInTheDocument();
    expect(screen.getByText("Articles discuss pairing panels with batteries.")).toBeInTheDocument();
    expect(screen.getByText("The same companies, framed around storage.")).toBeInTheDocument();
    expect(screen.getByText(/Low coverage 63%/)).toBeInTheDocument();
    expect(screen.getByText("0.421")).toBeInTheDocument();
    expect(screen.getByText("0.120 ± 0.050")).toBeInTheDocument();

    expect(screen.getByText("2 attributed articles")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /Example Labs pairs recycled panels/ }),
    ).toHaveAttribute("href", "/runs/default/articles/501");
    expect(screen.getByRole("link", { name: /Analytics/ })).toHaveAttribute(
      "href",
      "/runs/default/shifts/11/analytics",
    );
  });

  it("reports a missing shift without offering a retry", async () => {
    mockApi(base);
    renderAt("/runs/default/shifts/99");

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Not found.");
    expect(within(alert).queryByRole("button")).not.toBeInTheDocument();
  });

  it("offers a retry when the API cannot be reached", async () => {
    const fetchStub = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetchStub);
    renderAt("/runs/default/shifts/11");

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The API could not be reached.");
    const calls = fetchStub.mock.calls.length;
    await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(fetchStub.mock.calls.length).toBeGreaterThan(calls));
  });
});

describe("shift analytics", () => {
  it("breaks the attributed articles down and shows the model internals", async () => {
    mockApi({
      ...base,
      "/shifts/11": fixtures.shiftDetail,
      "/runs/default/topics/3/diagnostics": fixtures.topicDiagnostics,
    });
    renderAt("/runs/default/shifts/11/analytics");

    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
      "Solar panel recycling",
    );
    expect(screen.getByText("Shift detected on 15 January 2024")).toBeInTheDocument();
    expect(screen.getByText("3 days")).toBeInTheDocument();
    expect(screen.getByText("16 Jan 2024 to 18 Jan 2024")).toBeInTheDocument();
    const mix = screen.getByRole("list", { name: "Categories" });
    expect(
      within(mix)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual(["Energy2", "Climate1"]);

    const keywords = screen
      .getByRole("heading", { name: "Keyword attribution" })
      .closest("section")!;
    const rows = within(keywords).getAllByRole("row");
    expect(rows[1]).toHaveTextContent("battery storage");
    expect(rows[1]).toHaveTextContent("Entered");
    expect(rows[1]).toHaveTextContent("- → 0.210");
    expect(rows[2]).toHaveTextContent("#1 → #6");

    const grounding = screen
      .getByRole("heading", { name: "Grounding of the interpretation" })
      .closest("section")!;
    expect(within(grounding).getByText("not found", { exact: false })).toBeInTheDocument();
    expect(within(grounding).getByText("#1, #2")).toBeInTheDocument();
    expect(within(grounding).getByText("$0.00042")).toBeInTheDocument();
    expect(within(grounding).getByText("1,200 in, 180 out")).toBeInTheDocument();

    expect(
      await screen.findByRole("link", { name: "Recycled silicon finds a second market" }),
    ).toHaveAttribute("href", "/runs/default/articles/601");
  });
});

describe("topic list", () => {
  const list = "/runs/default/topic-index?keywords=8&limit=20&offset=0";
  const routes = {
    ...base,
    "/user-topics?run=default&keywords=8&limit=200": fixtures.page([]),
  };

  it("shows topics as cards with status, keywords and figures", async () => {
    mockApi({ ...routes, [list]: fixtures.page(fixtures.topicIndex) });
    renderAt("/runs/default/topics");

    expect(await screen.findByText("2 detected topics")).toBeInTheDocument();
    const labelled = screen.getByRole("link", { name: /Solar panel recycling/ });
    expect(labelled).toHaveAttribute("href", "/runs/default/topics/3");
    expect(labelled).toHaveTextContent("Active");
    expect(labelled).toHaveTextContent("94");
    const unlabelled = screen.getByRole("link", { name: /drone, delivery, warehouse/ });
    expect(unlabelled).toHaveTextContent("Retired");
    expect(unlabelled).toHaveTextContent("No description for this topic yet.");
  });

  it("filters by status and explains an empty result", async () => {
    const { requests } = mockApi({
      ...routes,
      [list]: fixtures.page(fixtures.topicIndex),
      "/runs/default/topic-index?status=retired&keywords=8&limit=20&offset=0": fixtures.page([]),
    });
    renderAt("/runs/default/topics");

    await userEvent.click(await screen.findByRole("button", { name: "Retired" }));
    await expectRequested(
      requests,
      "/runs/default/topic-index?status=retired&keywords=8&limit=20&offset=0",
    );
    expect(await screen.findByText("No detected topics found")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Reset filters" }));
    expect(await screen.findByText("2 detected topics")).toBeInTheDocument();
  });
});

describe("topic detail", () => {
  it("shows the topic's figures, label history and shifts", async () => {
    mockApi({
      ...base,
      "/runs/default/topics/3": fixtures.topicDetail,
      "/shifts?run=default&topic_id=3&limit=200&offset=0": fixtures.page([
        fixtures.birthSummary,
        fixtures.shiftSummary,
      ]),
    });
    renderAt("/runs/default/topics/3");

    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
      "Solar panel recycling",
    );
    expect(screen.getByText("94")).toBeInTheDocument();
    expect(await screen.findByText("2", { selector: ".stat-value" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Articles per period/ })).toBeInTheDocument();

    const labels = screen.getByRole("heading", { name: "Label history" }).closest("section")!;
    const items = within(labels).getAllByRole("listitem");
    expect(items[0]).toHaveTextContent("Solar panel recycling");
    expect(items[0]).toHaveTextContent("Current");
    expect(items[1]).toHaveTextContent("1 Jan 2024 to 15 Jan 2024");

    const shifts = screen.getByRole("list", { name: "Shifts of this topic" });
    expect(within(shifts).getAllByRole("link")[0]).toHaveAttribute(
      "href",
      "/runs/default/shifts/11",
    );
    expect(screen.getByRole("link", { name: /Analytics/ })).toHaveAttribute(
      "href",
      "/runs/default/topics/3/analytics",
    );
  });
});

describe("topic analytics", () => {
  it("shows stability figures, relabelling, driver articles and keyword history", async () => {
    mockApi({
      ...base,
      "/runs/default/topics/3": fixtures.topicDetail,
      "/runs/default/topics/3/diagnostics": fixtures.topicDiagnostics,
    });
    renderAt("/runs/default/topics/3/analytics");

    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
      "Solar panel recycling",
    );
    expect(screen.getByText("85%")).toBeInTheDocument();
    expect(screen.getByText("relabelled below 50%")).toBeInTheDocument();

    const relabels = screen.getByRole("heading", { name: "Relabelling" }).closest("section")!;
    const items = within(relabels).getAllByRole("listitem");
    expect(items[0]).toHaveTextContent('Replaced "Panel recycling start-ups"');
    expect(items[0]).toHaveTextContent("42%");
    expect(items[1]).toHaveTextContent("First label");

    expect(
      screen.getByRole("link", { name: "Recycled silicon finds a second market" }),
    ).toHaveAttribute("href", "/runs/default/articles/601");

    const history = (await screen.findByRole("heading", { name: "Keyword history" })).closest(
      "section",
    )!;
    const changes = [...history.querySelectorAll("time")].map((time) => time.textContent);
    expect(changes).toEqual(["15 Jan 2024", "1 Jan 2024"]);
    expect(within(history).getByText("battery storage")).toHaveClass("chip-new");
  });
});

describe("article list", () => {
  const list = "/runs/default/articles?order=desc&limit=20&offset=0";

  it("lists articles with their topic or outlier status", async () => {
    mockApi({ ...base, ...topicIndex, [list]: fixtures.page(fixtures.runArticles) });
    renderAt("/runs/default/articles");

    expect(await screen.findByText("2 articles")).toBeInTheDocument();
    const cards = screen.getByRole("list", { name: "Articles" });
    const items = within(cards).getAllByRole("listitem");
    expect(within(items[0]!).getByRole("link", { name: /Example Labs/ })).toHaveAttribute(
      "href",
      "/runs/default/articles/501",
    );
    expect(items[0]).toHaveTextContent("Solar panel recycling");
    expect(items[1]).toHaveTextContent("Outlier");
    expect(
      within(items[1]!).getByRole("link", { name: /Open the original article/ }),
    ).toHaveAttribute("href", "https://wire.example/odd");
  });

  it("takes its filters from the address and changes them", async () => {
    const filtered =
      "/runs/default/articles?topic_id=3&since=2024-01-15&until=2024-01-21&order=desc&limit=20&offset=0";
    const { requests } = mockApi({
      ...base,
      ...topicIndex,
      [filtered]: fixtures.page([fixtures.runArticles[0]!]),
      "/runs/default/articles?outliers=true&since=2024-01-15&until=2024-01-21&order=desc&limit=20&offset=0":
        fixtures.page([fixtures.runArticles[1]!]),
    });
    renderAt("/runs/default/articles?topic=3&since=2024-01-15&until=2024-01-21");

    expect(await screen.findByText("1 article")).toBeInTheDocument();
    expect(screen.getByLabelText("From")).toHaveValue("2024-01-15");
    await waitFor(() => expect(screen.getByLabelText("Topic")).toHaveValue("3"));

    await userEvent.selectOptions(screen.getByLabelText("Topic"), "");
    await userEvent.click(screen.getByRole("button", { name: "Outliers only" }));
    await expectRequested(
      requests,
      "/runs/default/articles?outliers=true&since=2024-01-15&until=2024-01-21&order=desc&limit=20&offset=0",
    );
    expect(await screen.findByText("A one-off story the model left alone")).toBeInTheDocument();
  });
});

describe("article detail", () => {
  it("shows the text, the topic in the run and the shifts the article is attributed to", async () => {
    mockApi({
      ...base,
      "/articles/501": fixtures.article,
      "/runs/default/articles/501": fixtures.assignment,
      "/shifts?run=default&article_id=501&order=desc&limit=200&offset=0": fixtures.page([
        fixtures.shiftSummary,
      ]),
    });
    renderAt("/runs/default/articles/501");

    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
      "Example Labs pairs recycled panels with battery storage",
    );
    expect(screen.getByText("16 Jan 2024, 09:00 UTC")).toBeInTheDocument();
    expect(
      screen.getByText("Example Labs announced a storage product built from recycled panels."),
    ).toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /^Solar panel recycling$/ })).toHaveAttribute(
      "href",
      "/runs/default/topics/3",
    );
    const shifts = await screen.findByRole("list", { name: "Shifts with this article" });
    expect(within(shifts).getByRole("link")).toHaveAttribute("href", "/runs/default/shifts/11");
  });

  it("says when the run did not process the article", async () => {
    mockApi({
      ...base,
      "/articles/501": fixtures.article,
      "/shifts?run=default&article_id=501&order=desc&limit=200&offset=0": fixtures.page([]),
    });
    renderAt("/articles/501");

    expect(await screen.findByText("This run did not process the article.")).toBeInTheDocument();
    expect(screen.getByText("No shift is attributed to this article.")).toBeInTheDocument();
  });
});

describe("daily briefing", () => {
  const history = "/runs/default/briefings?limit=10&offset=0";
  const briefingRoutes = {
    ...base,
    [history]: fixtures.page(fixtures.briefings),
    "/runs/default/briefings?limit=1": fixtures.page(fixtures.briefings.slice(0, 1), 2),
    "/runs/default/briefings/2024-01-28": fixtures.briefingDetail,
  };

  it("opens the latest briefing with its sections, linked inputs and history", async () => {
    mockApi(briefingRoutes);
    renderAt("/runs/default/briefings");

    expect(
      await screen.findByRole("heading", {
        level: 1,
        name: "Storage takes over the solar recycling story.",
      }),
    ).toBeInTheDocument();
    expect(screen.getByText("Sunday, 28 January 2024")).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(within(nav).getByRole("link", { name: "Briefing" })).toHaveAttribute(
      "aria-current",
      "page",
    );

    const news = screen.getByText("News of the day").closest("section")!;
    expect(within(news).getByText(/led with 6 articles/)).toBeInTheDocument();
    const topics = within(news).getByRole("list", { name: "Most active topics of the day" });
    expect(within(topics).getByRole("link", { name: "Solar panel recycling" })).toHaveAttribute(
      "href",
      "/runs/default/topics/3",
    );
    expect(within(topics).getByRole("link", { name: "6 articles" })).toHaveAttribute(
      "href",
      "/runs/default/articles?topic=3&since=2024-01-28&until=2024-01-28",
    );
    expect(within(topics).getByRole("link", { name: "Topic 8" })).toBeInTheDocument();
    expect(within(topics).getAllByText("Not mentioned in the briefing")).toHaveLength(1);
    // A user topic leads to its own page and is marked as the user's.
    const userTopic = within(topics).getByRole("link", { name: "Grid storage" });
    expect(userTopic).toHaveAttribute("href", "/runs/default/user-topics/4");
    expect(within(userTopic.closest("li")!).getByText("Your topic")).toBeInTheDocument();
    expect(within(userTopic.closest("li")!).getByText("4 articles")).toBeInTheDocument();

    const shifts = screen.getByText("Shifts of the past 7 days").closest("section")!;
    expect(within(shifts).getByText("One topic drifted from subsidies to storage.")).toBeVisible();
    const cards = within(shifts).getAllByRole("link");
    expect(cards.map((card) => card.getAttribute("href"))).toEqual([
      "/runs/default/shifts/11",
      "/runs/default/shifts/user/21",
    ]);
    expect(cards[0]).toHaveTextContent("Solar panel recycling");
    expect(cards[1]).toHaveTextContent("Grid storage");

    const outliers = screen.getByText("What did not fit").closest("section")!;
    expect(
      within(outliers).getByRole("link", { name: /Invented panel auction draws few bidders/ }),
    ).toHaveAttribute("href", "/runs/default/articles/601");
    expect(within(outliers).queryByText("Invented event tickets on sale")).toBeNull();
    expect(
      within(outliers).getByRole("link", { name: "All 2 outliers of the day" }),
    ).toHaveAttribute(
      "href",
      "/runs/default/articles?since=2024-01-28&until=2024-01-28&outliers=1",
    );

    expect(screen.getByText("Every input it names was in the prompt")).toBeInTheDocument();
    expect(screen.getByText("demo-fixture")).toBeInTheDocument();
    expect(screen.getByText("Replayed from a recording")).toBeInTheDocument();

    const list = screen.getByRole("list", { name: "Daily briefings, newest first" });
    const entries = within(list).getAllByRole("link");
    expect(entries[0]).toHaveAttribute("aria-current", "page");
    expect(entries[1]).toHaveAttribute("href", "/runs/default/briefings/2024-01-27");
  });

  it("opens an earlier day from the history and flags weak grounding", async () => {
    const { requests } = mockApi({
      ...briefingRoutes,
      "/runs/default/briefings/2024-01-27": {
        ...fixtures.briefingDetail,
        ...fixtures.briefings[1],
        low_grounding: true,
        unknown_references: 1,
        outliers: [],
        shifts: [],
      },
    });
    renderAt("/runs/default/briefings/2024-01-28");

    const list = await screen.findByRole("list", { name: "Daily briefings, newest first" });
    await userEvent.click(within(list).getByRole("link", { name: /A quiet Saturday/ }));

    expect(
      await screen.findByRole("heading", {
        level: 1,
        name: "A quiet Saturday for invented panels.",
      }),
    ).toBeInTheDocument();
    expect(screen.getByText("It named 1 input that was not in the prompt")).toBeInTheDocument();
    expect(screen.getByText("No interpreted shift in the past 7 days.")).toBeInTheDocument();
    expect(within(list).getByRole("link", { name: /A quiet Saturday/ })).toHaveAttribute(
      "aria-current",
      "page",
    );
    // A day in the address needs no request for the latest briefing.
    expect(requests).not.toContain(normalise("/runs/default/briefings?limit=1"));
  });

  it("explains how to write the first briefing", async () => {
    mockApi({
      ...base,
      [history]: fixtures.page([]),
      "/runs/default/briefings?limit=1": fixtures.page([]),
    });
    renderAt("/runs/default/briefings");

    expect(await screen.findByText("No daily briefing yet")).toBeInTheDocument();
    expect(screen.getByText("narrative-drift briefing --run default")).toBeInTheDocument();
    expect(screen.getByText("No earlier briefings.")).toBeInTheDocument();
  });
});

describe("analyst dashboard", () => {
  it("shows run health figures, trends and the LLM usage ledger", async () => {
    mockApi({
      ...base,
      "/runs/default/diagnostics": fixtures.runDiagnostics,
      "/system/llm-usage": fixtures.llmUsage,
    });
    renderAt("/runs/default/analyst");

    const processed = (await screen.findByText("Processed up to")).closest("div")!;
    expect(processed).toHaveTextContent("28 Jan 2024");
    expect(processed).toHaveTextContent(
      "updated 29 Jan 2024, 06:15 UTC · period: week · test-encoder",
    );
    const tiles = processed.closest("dl")!;
    expect(within(tiles).getByText("6%")).toBeInTheDocument();
    expect(within(tiles).getByText("shifts in 4 periods")).toBeInTheDocument();
    expect(await within(tiles).findByText("5K tokens · $0.0021 in total")).toBeInTheDocument();
    expect(within(tiles).getByText("5")).toBeInTheDocument();
    expect(
      screen.getByRole("img", { name: /Keyword stability and label coverage/ }),
    ).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Shift onsets per period/ })).toBeInTheDocument();

    const ledger = screen.getByRole("heading", { name: /Token usage/ }).closest("section")!;
    const rows = within(ledger).getAllByRole("row");
    expect(rows[1]).toHaveTextContent("interpret");
    expect(rows[2]).toHaveTextContent("topic label");
    expect(rows.at(-1)).toHaveTextContent("Total");
    expect(rows.at(-1)).toHaveTextContent("4,400");

    fireEvent.change(screen.getByLabelText("From"), { target: { value: "2024-01-15" } });
    expect(await within(tiles).findByText("shifts in 2 periods")).toBeInTheDocument();
    expect(within(tiles).getByText("1")).toBeInTheDocument();
  });
});
