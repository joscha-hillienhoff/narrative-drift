import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import * as fixtures from "./fixtures";
import { mockApi, renderAt } from "./render";

const base = { "/runs": fixtures.runs };

describe("topic list", () => {
  it("shows labels, keywords for unlabelled topics, sizes and links", async () => {
    mockApi({
      ...base,
      "/runs/default/timeline": fixtures.timeline,
      "/runs/default/topics?keywords=8&limit=50&offset=0": fixtures.topicList,
    });
    renderAt("/runs/default/topics");

    const labelled = await screen.findByRole("link", { name: "Solar panel recycling" });
    expect(labelled).toHaveAttribute("href", "/runs/default/topics/3");
    expect(screen.getByRole("link", { name: "drone, delivery, warehouse" })).toHaveAttribute(
      "href",
      "/runs/default/topics/7",
    );
    expect(screen.getByText("42")).toBeInTheDocument();
    expect(labelled.closest("ol")).toHaveTextContent("Retired");
    expect(screen.getAllByText("solar panel")).not.toHaveLength(0);
    expect(screen.getByText(/2 topics at 2024-01-22 to 2024-01-28/)).toBeInTheDocument();
  });

  it("asks for another checkpoint when there are no topics", async () => {
    mockApi({
      ...base,
      "/runs/default/timeline": fixtures.timeline,
      "/runs/default/topics?status=retired&keywords=8&limit=50&offset=0": {
        ...fixtures.topicList,
        items: [],
        total: 0,
      },
    });
    renderAt("/runs/default/topics?status=retired");

    expect(await screen.findByText("No topics at this checkpoint")).toBeInTheDocument();
  });
});

describe("shift detail", () => {
  it("shows the interpretation with its grounding, keyword changes, articles and cost", async () => {
    mockApi({ ...base, "/shifts/11": fixtures.shiftDetail });
    renderAt("/runs/default/shifts/11");

    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
      "Drift of Solar panel recycling",
    );
    expect(screen.getByText("Coverage moved from subsidies to storage.")).toBeInTheDocument();
    expect(screen.getByText("Articles discussed recycling subsidies.")).toBeInTheDocument();
    expect(screen.getByText("Narrative shift")).toBeInTheDocument();
    expect(screen.getByText("Low coverage")).toBeInTheDocument();
    expect(screen.getByText("63%")).toBeInTheDocument();
    expect(screen.getByText("not found")).toBeInTheDocument();

    const keywords = screen.getByRole("heading", { name: "Keyword changes" }).parentElement!;
    const rows = within(keywords).getAllByRole("row");
    expect(rows[1]).toHaveTextContent("battery storage");
    expect(rows[1]).toHaveTextContent("Entered");
    expect(rows[1]).toHaveTextContent("0.210 (#2)");
    expect(rows[2]).toHaveTextContent("0.300 (#1)");

    expect(
      screen.getByRole("link", { name: "Example Labs pairs recycled panels with battery storage" }),
    ).toHaveAttribute("href", "/articles/501");
    expect(screen.getByText(/displacement 0.270/)).toBeInTheDocument();
    expect(screen.getByText("$0.00042")).toBeInTheDocument();
    expect(screen.getByText("1,200 in, 180 out")).toBeInTheDocument();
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

describe("timeline", () => {
  it("draws the largest topics with shift markers and filters by date and topic", async () => {
    const { requests } = mockApi({
      ...base,
      "/runs/default/timeline": fixtures.timeline,
      "/runs/default/timeline?since=2024-01-08": fixtures.timeline,
    });
    renderAt("/runs/default/timeline");

    const legend = await screen.findByRole("list", { name: "Topics" });
    expect(within(legend).getByText("Solar panel recycling")).toBeInTheDocument();
    expect(within(legend).getByText("Topic 7")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: "Drift of Solar panel recycling at 2024-01-15" }),
    ).toHaveAttribute("href", "/runs/default/shifts/11");

    await userEvent.click(screen.getByText("Topics (2 of 8)"));
    await userEvent.click(screen.getByRole("checkbox", { name: /Topic 7/ }));
    expect(within(legend).queryByText("Topic 7")).not.toBeInTheDocument();
    expect(screen.getByText("Topics (1 of 8)")).toBeInTheDocument();

    await userEvent.type(screen.getByLabelText("From"), "2024-01-08");
    await waitFor(() => expect(requests).toContain("/runs/default/timeline?since=2024-01-08"));
  });
});

describe("shift list", () => {
  it("lists shifts and filters them by type", async () => {
    const { requests } = mockApi({
      ...base,
      "/shifts?run=default&order=desc&limit=50&offset=0": fixtures.shiftPage,
      "/shifts?run=default&type=drift&order=desc&limit=50&offset=0": fixtures.shiftPage,
    });
    renderAt("/runs/default/shifts");

    const row = (await screen.findByRole("link", { name: "2024-01-15" })).closest("tr")!;
    expect(row).toHaveTextContent("Drift");
    expect(row).toHaveTextContent("Solar panel recycling");
    expect(row).toHaveTextContent("3.10");
    expect(row).toHaveTextContent("Low coverage");

    await userEvent.click(screen.getByRole("checkbox", { name: "Drift" }));
    await waitFor(() =>
      expect(requests).toContain("/shifts?run=default&type=drift&order=desc&limit=50&offset=0"),
    );
  });
});

describe("topic detail", () => {
  it("shows the label history and the checkpoints where keywords changed", async () => {
    mockApi({
      ...base,
      "/runs/default/topics/3": fixtures.topicDetail,
      "/shifts?run=default&topic_id=3&limit=200": fixtures.shiftPage,
    });
    renderAt("/runs/default/topics/3");

    expect(await screen.findByRole("heading", { level: 1 })).toHaveTextContent(
      "Solar panel recycling",
    );
    const history = screen.getByRole("heading", { name: "Keyword history" }).parentElement!;
    expect(within(history).getByText("2024-01-15")).toBeInTheDocument();
    expect(within(history).getByText("2024-01-01")).toBeInTheDocument();
    expect(within(history).queryByText("2024-01-08")).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "2024-01-15" })).toHaveAttribute(
      "href",
      "/runs/default/shifts/11",
    );
  });
});

describe("system page", () => {
  it("shows counts, runs and the cost summary", async () => {
    mockApi({ ...base, "/system": fixtures.system });
    renderAt("/system");

    expect(await screen.findByText("Version 0.1.0", { exact: false })).toBeInTheDocument();
    expect(screen.getAllByText("1,200")).toHaveLength(2);
    const costs = screen.getByRole("heading", { name: "LLM costs" }).parentElement!;
    expect(within(costs).getByText("Total")).toBeInTheDocument();
    expect(within(costs).getAllByText("$0.00")).toHaveLength(2);
    const runsSection = screen.getByRole("heading", { name: "Runs" }).parentElement!;
    expect(await within(runsSection).findByRole("link", { name: "default" })).toHaveAttribute(
      "href",
      "/runs/default/topics",
    );
  });

  it("sends the start page to the default run", async () => {
    mockApi({
      ...base,
      "/runs/default/timeline": fixtures.timeline,
      "/runs/default/topics?keywords=8&limit=50&offset=0": fixtures.topicList,
    });
    renderAt("/");

    expect(await screen.findByRole("heading", { name: "Topics" })).toBeInTheDocument();
  });
});
