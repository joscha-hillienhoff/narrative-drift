import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import * as fixtures from "./fixtures";
import { mockApi, normalise, renderAt } from "./render";

const base = { "/runs": fixtures.runs };
const entries = "/user-topics?run=default&keywords=5&limit=200";
const suggestions = "/runs/default/topic-index?keywords=5&limit=10";
const managementRoutes = {
  ...base,
  [entries]: fixtures.page([fixtures.userTopicEntry]),
  [suggestions]: fixtures.page(fixtures.topicIndex),
};
const detailRoutes = {
  ...base,
  "/runs/default/user-topics/4?keywords=12": fixtures.userTopicDetail,
  "/user-topic-shifts?run=default&user_topic_id=4&limit=200&offset=0": fixtures.page([
    fixtures.userShift,
  ]),
  "/runs/default/user-topics/4/articles?limit=10&offset=0": fixtures.page(
    [fixtures.userTopicArticle],
    1,
  ),
};
const userShifts =
  "/user-topic-shifts?run=default&since=2024-01-01&until=2024-01-28&order=desc&limit=200&offset=0";
const timelineRoutes = {
  ...base,
  "/runs/default/summary": fixtures.runSummary,
  "/runs/default/summary?since=2024-01-27&until=2024-01-27": fixtures.daySummary,
  "/shifts?run=default&since=2024-01-01&until=2024-01-28&order=desc&limit=200&offset=0":
    fixtures.page(fixtures.shifts),
  "/user-topics?limit=200": fixtures.page([fixtures.userTopic]),
  [userShifts]: fixtures.page([fixtures.userShift]),
};

const created = { ...fixtures.userTopic, id: 5, name: "Panel recycling" };

describe("topic management", () => {
  it("lists your topics with their results and is in the main navigation", async () => {
    mockApi(managementRoutes);
    renderAt("/runs/default/user-topics");

    expect(
      await screen.findByRole("heading", { level: 1, name: "Topic management" }),
    ).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(within(nav).getByRole("link", { name: "Your topics" })).toHaveAttribute(
      "aria-current",
      "page",
    );
    const list = await screen.findByRole("list", { name: "Your topics" });
    const item = list.firstElementChild as HTMLElement;
    expect(within(item).getByRole("link", { name: "Grid storage" })).toHaveAttribute(
      "href",
      "/runs/default/user-topics/4",
    );
    expect(item).toHaveTextContent("Your topic");
    expect(item).toHaveTextContent("grid storage");
    expect(item).toHaveTextContent("5 matched articles (3 with a keyword) · 1 shift");
    expect(screen.getByText("1 defined")).toBeInTheDocument();
  });

  it("creates a topic from a suggested detected topic", async () => {
    const { sent, requests } = mockApi({ ...managementRoutes, "POST /user-topics": created });
    renderAt("/runs/default/user-topics");

    const suggested = await screen.findByRole("list", { name: "Suggested topics" });
    await userEvent.click(
      within(suggested).getByRole("button", { name: "Add Solar panel recycling" }),
    );
    const form = screen.getByRole("form", { name: "Create topic" });
    expect(within(form).getByLabelText("Name")).toHaveValue("Solar panel recycling");
    expect(within(form).getByLabelText(/Keywords/)).toHaveValue("solar panel, recycling");

    const name = within(form).getByLabelText("Name");
    await userEvent.clear(name);
    await userEvent.type(name, "Panel recycling");
    await userEvent.click(within(form).getByRole("button", { name: "Create topic" }));

    expect(
      await screen.findByText("Panel recycling was created and matched in every run."),
    ).toBeInTheDocument();
    expect(sent).toEqual([
      {
        method: "POST",
        path: "/user-topics",
        body: {
          name: "Panel recycling",
          description: fixtures.topicIndex[0]!.description,
          keywords: ["solar panel", "recycling"],
        },
      },
    ]);
    expect(screen.queryByRole("form", { name: "Create topic" })).not.toBeInTheDocument();
    await waitFor(() =>
      expect(requests.filter((path) => path === normalise(entries))).toHaveLength(2),
    );
  });

  it("checks the form and shows the API's reason when saving fails", async () => {
    const { sent } = mockApi({
      ...managementRoutes,
      "POST /user-topics": new Response(
        JSON.stringify({ detail: "a user topic named Grid storage exists" }),
        { status: 409 },
      ),
    });
    renderAt("/runs/default/user-topics?new");

    const form = await screen.findByRole("form", { name: "Create topic" });
    await userEvent.type(within(form).getByLabelText("Name"), "Grid storage");
    await userEvent.click(within(form).getByRole("button", { name: "Create topic" }));
    expect(within(form).getByRole("alert")).toHaveTextContent(
      "Give the topic at least one keyword.",
    );
    expect(sent).toEqual([]);

    await userEvent.type(within(form).getByLabelText(/Keywords/), "battery, , storage");
    await userEvent.click(within(form).getByRole("button", { name: "Create topic" }));
    expect(await within(form).findByRole("alert")).toHaveTextContent(
      "a user topic named Grid storage exists",
    );
    expect(sent[0]!.body).toEqual({
      name: "Grid storage",
      description: "",
      keywords: ["battery", "storage"],
    });
  });

  it("edits and deletes a topic", async () => {
    const { sent } = mockApi({
      ...managementRoutes,
      "PUT /user-topics/4": { ...fixtures.userTopic, keywords: ["grid storage"] },
      "DELETE /user-topics/4": null,
    });
    renderAt("/runs/default/user-topics");

    const list = await screen.findByRole("list", { name: "Your topics" });
    await userEvent.click(within(list).getByRole("button", { name: "Edit" }));
    const form = within(list).getByRole("form", { name: "Save Grid storage" });
    const keywords = within(form).getByLabelText(/Keywords/);
    expect(keywords).toHaveValue("grid storage, battery");
    await userEvent.clear(keywords);
    await userEvent.type(keywords, "grid storage");
    await userEvent.click(within(form).getByRole("button", { name: "Save Grid storage" }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toMatchObject({ method: "PUT", path: "/user-topics/4" });
    expect(sent[0]!.body).toMatchObject({ keywords: ["grid storage"] });

    const reloaded = await screen.findByRole("list", { name: "Your topics" });
    await userEvent.click(within(reloaded).getByRole("button", { name: "Delete" }));
    const confirm = within(reloaded).getByRole("group", { name: "Delete Grid storage" });
    await userEvent.click(within(confirm).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1]).toEqual({ method: "DELETE", path: "/user-topics/4", body: undefined });
  });
});

describe("topic list with your topics", () => {
  const list = "/runs/default/topic-index?keywords=8&limit=20&offset=0";
  const routes = {
    ...base,
    [list]: fixtures.page(fixtures.topicIndex),
    "/user-topics?run=default&keywords=8&limit=200": fixtures.page([fixtures.userTopicEntry]),
  };

  it("shows your topics as marked cards above the detected topics", async () => {
    mockApi(routes);
    renderAt("/runs/default/topics");

    const yours = await screen.findByRole("list", { name: "Your topics" });
    const card = within(yours).getByRole("link", { name: /Grid storage/ });
    expect(card).toHaveAttribute("href", "/runs/default/user-topics/4");
    expect(card).toHaveTextContent("Your topic");
    expect(card).toHaveTextContent("storage");
    expect(card).toHaveTextContent("5");
    const detected = await screen.findByRole("list", { name: "Detected topics" });
    expect(within(detected).queryByText("Your topic")).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "+ New topic" })).toHaveAttribute(
      "href",
      "/runs/default/user-topics?new",
    );
  });

  it("filters by source", async () => {
    const { requests } = mockApi(routes);
    renderAt("/runs/default/topics?source=user");

    expect(await screen.findByRole("list", { name: "Your topics" })).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Status" })).not.toBeInTheDocument();
    expect(requests.some((path) => path.includes("topic-index"))).toBe(false);

    await userEvent.click(screen.getByRole("button", { name: "Detected" }));
    expect(await screen.findByRole("list", { name: "Detected topics" })).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "Your topics" })).not.toBeInTheDocument();
  });
});

describe("user topic detail", () => {
  it("shows the definition, figures, shifts and matched articles", async () => {
    mockApi(detailRoutes);
    renderAt("/runs/default/user-topics/4");

    expect(await screen.findByRole("heading", { level: 1, name: "Grid storage" })).toBeVisible();
    expect(screen.getAllByText("Your topic").length).toBeGreaterThan(0);
    expect(screen.getByText("Batteries that store solar power for the grid.")).toBeVisible();
    expect(screen.getByText("Matched articles", { selector: "dt" }).nextSibling).toHaveTextContent(
      "5",
    );
    expect(screen.getByText(/cosine distance up to 0\.231/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /Matched articles per period/ })).toBeInTheDocument();

    const shifts = await screen.findByRole("list", { name: "Shifts of this topic" });
    expect(within(shifts).getByRole("link")).toHaveAttribute(
      "href",
      "/runs/default/shifts/user/21",
    );
    expect(within(shifts).getByRole("link")).toHaveTextContent("Volume");

    const articles = await screen.findByRole("list", { name: "Matched articles" });
    expect(
      within(articles).getByRole("link", {
        name: "Example Labs pairs recycled panels with battery storage",
      }),
    ).toHaveAttribute("href", "/runs/default/articles/501");
    expect(articles).toHaveTextContent("Contains a keyword");
  });

  it("deletes the topic and returns to the topic management", async () => {
    const { sent } = mockApi({
      ...detailRoutes,
      ...managementRoutes,
      [entries]: fixtures.page([]),
      "DELETE /user-topics/4": null,
    });
    renderAt("/runs/default/user-topics/4");

    await userEvent.click(await screen.findByRole("button", { name: "Delete" }));
    const confirm = screen.getByRole("group", { name: "Delete Grid storage" });
    await userEvent.click(within(confirm).getByRole("button", { name: "Delete" }));
    expect(
      await screen.findByRole("heading", { level: 1, name: "Topic management" }),
    ).toBeInTheDocument();
    expect(sent).toEqual([{ method: "DELETE", path: "/user-topics/4", body: undefined }]);
    expect(await screen.findByText("No topics of your own yet.")).toBeInTheDocument();
  });

  it("explains a topic not computed in the run", async () => {
    mockApi({
      ...detailRoutes,
      "/runs/default/user-topics/4?keywords=12": {
        ...fixtures.userTopicDetail,
        result: null,
        history: [],
      },
    });
    renderAt("/runs/default/user-topics/4");

    expect(await screen.findByText("Not computed in this run yet.")).toBeInTheDocument();
  });
});

describe("user shift detail", () => {
  it("shows the figures, keyword changes and articles of a shift of your topic", async () => {
    mockApi({ ...base, "/user-topic-shifts/21": fixtures.userShiftDetail });
    renderAt("/runs/default/shifts/user/21");

    expect(await screen.findByRole("heading", { level: 1, name: "Grid storage" })).toBeVisible();
    expect(screen.getByText("Shift of your topic")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "To topic" })).toHaveAttribute(
      "href",
      "/runs/default/user-topics/4",
    );
    expect(
      screen.getByText("Articles in the period", { selector: "dt" }).nextSibling,
    ).toHaveTextContent("4");
    const table = screen.getByRole("table");
    expect(within(table).getByText("grid storage")).toBeInTheDocument();
    expect(within(table).getByText("Entered")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /Example Labs pairs recycled panels/ }),
    ).toHaveAttribute("href", "/runs/default/articles/501");
    expect(screen.getByText(/^No interpretation for this shift yet\./)).toBeInTheDocument();
    expect(screen.getAllByText("No description for this side of the shift.")).toHaveLength(2);
    expect(screen.queryByText("Model assessment")).not.toBeInTheDocument();
  });

  it("shows the interpretation of a shift of your topic like that of a detected topic", async () => {
    mockApi({ ...base, "/user-topic-shifts/21": fixtures.interpretedUserShiftDetail });
    renderAt("/runs/default/shifts/user/21");

    expect(await screen.findByRole("heading", { level: 1, name: "Grid storage" })).toBeVisible();
    expect(
      screen.getAllByText("More articles on pairing recycled panels with storage.").length,
    ).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Articles followed grid storage pilots.")).toBeInTheDocument();
    expect(screen.getByText("Model assessment")).toBeInTheDocument();
    expect(
      screen.getByText("The usual storage pilots, covered more often [Article 1]."),
    ).toBeInTheDocument();
    expect(screen.queryByText(/No interpretation/)).not.toBeInTheDocument();
  });
});

describe("timeline with your topics", () => {
  it("merges the shifts of your topics into the strip and the cards, marked as yours", async () => {
    mockApi({ ...timelineRoutes, ...detailRoutes });
    renderAt("/runs/default/timeline");

    const counters = await screen.findByRole("list", { name: "Shifts by type" });
    expect(counters).toHaveTextContent("3 shifts");
    expect(counters).toHaveTextContent("1 Volume");
    expect(counters).toHaveTextContent("1 of your topics");

    const strip = screen.getByRole("list", { name: "Shifts in time order" });
    expect(
      within(strip).getByRole("button", {
        name: "Volume of your topic Grid storage on 15 Jan 2024",
      }),
    ).toHaveTextContent("Your topic");

    const cards = screen.getByRole("list", { name: "Shift cards" });
    const links = within(cards).getAllByRole("link");
    expect(links.map((link) => link.getAttribute("href"))).toEqual([
      "/runs/default/shifts/11",
      "/runs/default/shifts/user/21",
      "/runs/default/shifts/12",
    ]);
    expect(links[1]).toHaveTextContent("Your topic");
    expect(links[1]).toHaveTextContent("Grid storage");
    expect(links[1]).toHaveTextContent("Not interpreted yet");

    const frequency = await screen.findByRole("list", { name: "Your topics frequency" });
    await userEvent.click(within(frequency).getByRole("button", { name: /Grid storage/ }));
    expect(
      await screen.findByRole("heading", { level: 1, name: "Grid storage" }),
    ).toBeInTheDocument();
  });

  it("shows the interpretation of a shift of your topic on its card", async () => {
    mockApi({
      ...timelineRoutes,
      ...detailRoutes,
      [userShifts]: fixtures.page([fixtures.interpretedUserShift]),
    });
    renderAt("/runs/default/timeline");

    const cards = await screen.findByRole("list", { name: "Shift cards" });
    const card = within(cards).getAllByRole("link")[1];
    expect(card).toHaveTextContent("More articles on pairing recycled panels with storage.");
    expect(card).toHaveTextContent("Volume change");
    expect(card).not.toHaveTextContent("Not interpreted");
  });

  it("narrows the timeline to one of your topics", async () => {
    const { requests } = mockApi({
      ...timelineRoutes,
      ...detailRoutes,
      "/user-topic-shifts?run=default&since=2024-01-01&until=2024-01-28&order=desc&user_topic_id=4&limit=200&offset=0":
        fixtures.page([fixtures.userShift]),
    });
    renderAt("/runs/default/timeline");

    const chips = await screen.findByRole("group", { name: "Topics" });
    expect(within(chips).getByRole("link", { name: "Manage topics" })).toHaveAttribute(
      "href",
      "/runs/default/user-topics",
    );
    await userEvent.click(within(chips).getByRole("button", { name: "Grid storage" }));
    expect(within(chips).getByRole("button", { name: "Grid storage" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    const counters = await screen.findByRole("list", { name: "Shifts by type" });
    await waitFor(() => expect(counters).toHaveTextContent("1 shift"));
    expect(await screen.findByText(/Only the shifts of Grid storage are shown/)).toBeVisible();
    expect(requests).toContain(
      normalise(
        "/user-topic-shifts?run=default&since=2024-01-01&until=2024-01-28&order=desc&user_topic_id=4&limit=200&offset=0",
      ),
    );
  });
});
