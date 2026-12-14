import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Bootstrap, OfflineJob, TrainingDataset } from "../features/run-control/types";
import type { CriticDefaults, CriticDiagnostic, ReturnData, ReturnDistribution } from "../features/tools/api";

const mocks = vi.hoisted(() => ({
  getBootstrap: vi.fn(), listTrainingDatasets: vi.fn(), getCriticDefaults: vi.fn(),
  listCriticDiagnostics: vi.fn(), getCriticDiagnostic: vi.fn(), startCriticDiagnostic: vi.fn(),
  stopCriticDiagnostic: vi.fn(), deleteCriticDiagnostic: vi.fn(),
  getReturnDefaults: vi.fn(), listReturnDistributions: vi.fn(), getReturnDistribution: vi.fn(),
  startReturnDistribution: vi.fn(), stopReturnDistribution: vi.fn(), deleteReturnDistribution: vi.fn(),
  getReturnData: vi.fn(), checkRobot: vi.fn(),
  listRobotTasks: vi.fn(), createRobotTask: vi.fn(), deleteRobotTask: vi.fn(),
}));
vi.mock("../features/robot/api", () => mocks);
vi.mock("../features/run-control/api", () => ({ getBootstrap: mocks.getBootstrap, listTrainingDatasets: mocks.listTrainingDatasets }));
vi.mock("../features/tools/api", () => mocks);
vi.mock("../features/training/JobMonitor", () => ({
  JobMonitor: ({ initial }: { initial: OfflineJob }) => <div data-testid="job-monitor" data-status={initial.status}>日志 {initial.id}</div>,
}));
import { ToolsPage } from "./ToolsPage";

const task = { task_id: "task-a", family_id: "family-a", family_label: "Place bowl", level: "LEVEL1", task_name: "task-a", prompt: "place bowl", init_state_count: 10, init_state_index_min: 0, init_state_index_max: 9 };
const policy = { policy_id: "base", label: "Registered model", kind: "base" as const,
  base_checkpoint: "base", stats_key: "stats", training_step: null, compatibility_sha256: null,
  io: { native_action_horizon: 50, replay_horizon: 50 },
  inference: { open_loop_steps: 5, max_open_loop_steps: 50 } };
const bootstrap = { config: { max_steps: 300, seed: 7 }, model: { policy_id: "base" },
  policy_catalog: [policy], task, task_catalog: [task] } as Bootstrap;
const dataset = { id: "ds-a", name: "Takeover", task_id: "task-a", integrity_status: "HEALTHY" } as TrainingDataset;
const defaults: CriticDefaults = { train_steps: 3000, batch_size: 32,
  reward_sources: ["final", "rynnvalue"], default_reward_source: "final" };
const job = { id: "critic-1", kind: "critic_diagnostic", status: "QUEUED", dataset_id: "ds-a",
  created_at: "2026-10-22T00:00:00Z", started_at: null, completed_at: null, stage: "queued",
  stage_label: "等待前序任务完成", error: null, output_path: "/tmp/critic-1", log_size: 0,
  parameters: { policy_id: "base", policy_label: "Registered model", dataset_name: "Takeover", train_steps: 3000, batch_size: 32 },
} as CriticDiagnostic;

describe("critic diagnostic tools", () => {
  afterEach(() => { cleanup(); vi.restoreAllMocks(); });
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.getBootstrap.mockResolvedValue(bootstrap);
    mocks.listTrainingDatasets.mockResolvedValue([dataset]);
    mocks.getCriticDefaults.mockResolvedValue(defaults);
    mocks.listCriticDiagnostics.mockResolvedValue({ jobs: [] });
    mocks.startCriticDiagnostic.mockResolvedValue(job);
    mocks.getCriticDiagnostic.mockResolvedValue(job);
    mocks.stopCriticDiagnostic.mockResolvedValue({ ...job, status: "CANCELED" });
    mocks.deleteCriticDiagnostic.mockResolvedValue({ deleted: job.id });
    mocks.getReturnDefaults.mockResolvedValue({ return_samples: 256, policy_ids: ["vf"] });
    mocks.listReturnDistributions.mockResolvedValue({ jobs: [] });
  });

  it("submits existing dataset rewards and model-owned execution settings without actor options", async () => {
    render(<ToolsPage />);
    const start = screen.getByRole("button", { name: "开始诊断" }) as HTMLButtonElement;
    await waitFor(() => expect(start.disabled).toBe(false));
    expect(mocks.listTrainingDatasets).toHaveBeenCalledWith("task-a");
    expect((screen.getByLabelText("每次预测执行步数") as HTMLInputElement).value).toBe("5");
    fireEvent.change(screen.getByLabelText("Rollout 控制步数"), { target: { value: "240" } });
    fireEvent.change(screen.getByLabelText("训练步数"), { target: { value: "120" } });
    fireEvent.change(screen.getByLabelText("Batch size"), { target: { value: "16" } });
    fireEvent.change(screen.getByLabelText("初始状态索引"), { target: { value: "3" } });
    fireEvent.click(start);
    await waitFor(() => expect(mocks.startCriticDiagnostic).toHaveBeenCalledWith({
      dataset_id: "ds-a", reward_source: "final", task_id: "task-a", policy_id: "base",
      max_steps: 240, open_loop_steps: 5, seed: 7, init_state_index: 3, train_steps: 120, batch_size: 16,
    }));
    expect(await screen.findByTestId("job-monitor")).toHaveProperty("textContent", "日志 critic-1");
    expect(screen.queryByText(/Actor loss/)).toBeNull();
  });

  it("blocks diagnostics when no sealed dataset reward is available", async () => {
    mocks.getCriticDefaults.mockResolvedValue({ ...defaults, reward_sources: [], default_reward_source: null });
    render(<ToolsPage />);
    await screen.findByText(/请先在数据集页面配置并完成奖励评价/);
    const start = screen.getByRole("button", { name: "开始诊断" }) as HTMLButtonElement;
    expect(start.disabled).toBe(true);
    fireEvent.click(start);
    expect(mocks.startCriticDiagnostic).not.toHaveBeenCalled();
  });

  it("changes defaults by policy variant and validates against native output rather than eight steps", async () => {
    mocks.getBootstrap.mockResolvedValue({ ...bootstrap, policy_catalog: [policy,
      { ...policy, policy_id: "other", label: "Another variant", inference: { open_loop_steps: 10, max_open_loop_steps: 50 } },
    ] });
    render(<ToolsPage />);
    const start = screen.getByRole("button", { name: "开始诊断" }) as HTMLButtonElement;
    await waitFor(() => expect(start.disabled).toBe(false));
    const execution = screen.getByLabelText("每次预测执行步数") as HTMLInputElement;
    expect(execution.max).toBe("50");
    fireEvent.change(screen.getByLabelText("模型"), { target: { value: "other" } });
    expect(execution.value).toBe("10");
    fireEvent.change(execution, { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText("Batch size"), { target: { value: "24" } });
    expect(execution.value).toBe("12");
    expect(start.disabled).toBe(false);
    fireEvent.change(execution, { target: { value: "51" } });
    expect(start.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("模型"), { target: { value: "base" } });
    expect(execution.value).toBe("5");
  });

  it("only offers healthy datasets belonging to the selected task", async () => {
    mocks.listTrainingDatasets.mockResolvedValue([dataset,
      { ...dataset, id: "wrong", task_id: "other-task", name: "Other task dataset" },
      { ...dataset, id: "broken", integrity_status: "BROKEN", name: "Broken dataset" },
    ]);
    render(<ToolsPage />);
    await screen.findByRole("option", { name: "Takeover" });
    expect(screen.queryByRole("option", { name: "Other task dataset" })).toBeNull();
    expect(screen.queryByRole("option", { name: "Broken dataset" })).toBeNull();
  });

  it("enforces the same training-step and batch-size bounds as the backend", async () => {
    render(<ToolsPage />);
    const start = screen.getByRole("button", { name: "开始诊断" }) as HTMLButtonElement;
    await waitFor(() => expect(start.disabled).toBe(false));
    const train = screen.getByLabelText("训练步数") as HTMLInputElement;
    const batch = screen.getByLabelText("Batch size") as HTMLInputElement;
    expect(train.max).toBe("1000000");
    expect(batch.max).toBe("4096");
    fireEvent.change(train, { target: { value: "1000000" } });
    fireEvent.change(batch, { target: { value: "4096" } });
    expect(start.disabled).toBe(false);
    fireEvent.change(train, { target: { value: "1000001" } });
    expect(start.disabled).toBe(true);
    fireEvent.change(train, { target: { value: "3000" } });
    fireEvent.change(batch, { target: { value: "4097" } });
    expect(start.disabled).toBe(true);
    fireEvent.click(start);
    expect(mocks.startCriticDiagnostic).not.toHaveBeenCalled();
  });

  it("does not apply stale reward defaults after switching dataset", async () => {
    mocks.listTrainingDatasets.mockResolvedValue([dataset, { ...dataset, id: "ds-b", name: "Second dataset" }]);
    let resolveOld!: (value: CriticDefaults) => void;
    mocks.getCriticDefaults.mockImplementation((id) => id === "ds-a"
      ? new Promise<CriticDefaults>((resolve) => { resolveOld = resolve; })
      : Promise.resolve({ ...defaults, reward_sources: ["stage"], default_reward_source: "stage" }));
    render(<ToolsPage />);
    await waitFor(() => expect(mocks.getCriticDefaults).toHaveBeenCalledWith("ds-a"));
    fireEvent.change(screen.getByLabelText("训练数据集"), { target: { value: "ds-b" } });
    await screen.findByRole("option", { name: "Stage" });
    await act(async () => resolveOld(defaults));
    expect((screen.getByLabelText("已有奖励") as HTMLSelectElement).value).toBe("stage");
    expect(screen.queryByRole("option", { name: "RynnValue" })).toBeNull();
  });

  it("restores job logs, critic progress, figures and downloadable numerical results", async () => {
    const completed: CriticDiagnostic = { ...job, status: "COMPLETED", critic_progress: {
      train_step: 3000, train_steps: 3000, q_loss: .03, value_loss: .01,
    }, diagnostic_summary: { rollout_steps: 240 }, artifacts: {
      "qv.png": "/qv.png", "training.png": "/training.png", "qv.csv": "/qv.csv",
      "qv.npz": "/qv.npz", "summary.json": "/summary.json", "critic.pt": "/critic.pt",
      "effective_config.yaml": "/effective_config.yaml",
    } };
    mocks.listCriticDiagnostics.mockResolvedValue({ jobs: [completed] });
    mocks.getCriticDiagnostic.mockResolvedValue(completed);
    render(<ToolsPage />);
    expect(await screen.findByRole("img", { name: "Rollout Q / V" })).toHaveProperty("src", "http://localhost:3000/qv.png");
    expect(screen.getByRole("img", { name: "Critic 训练曲线" })).toBeTruthy();
    expect(screen.getByTestId("job-monitor").textContent).toBe("日志 critic-1");
    expect(screen.getByLabelText("Critic 训练进度").textContent).toContain("3000 / 3000");
    expect(screen.getByRole("link", { name: "Q/V CSV" }).getAttribute("href")).toBe("/qv.csv");
    expect(screen.getByRole("link", { name: "Critic checkpoint" })).toBeTruthy();
    expect(screen.getByText(/不是策略真实回报/)).toBeTruthy();
  });

  it("shows rollout progress without undefined training steps or critic losses", async () => {
    const rollout: CriticDiagnostic = { ...job, status: "RUNNING", critic_progress: {
      phase: "rollout", rollout_step: 120, rollout_steps: 300,
    } };
    mocks.listCriticDiagnostics.mockResolvedValue({ jobs: [rollout] });
    mocks.getCriticDiagnostic.mockResolvedValue(rollout);
    render(<ToolsPage />);
    const progress = await screen.findByLabelText("Critic 训练进度");
    await waitFor(() => expect(progress.textContent).toContain("生成 Rollout"));
    expect(progress.textContent).toContain("120 / 300");
    expect(progress.textContent).not.toContain("undefined");
    expect(within(progress).queryByText("Q loss")).toBeNull();
    expect(within(progress).getByRole("progressbar").getAttribute("max")).toBe("300");
  });

  it("warns when a rollout chunk length was not represented in critic training", async () => {
    const completed: CriticDiagnostic = { ...job, status: "COMPLETED", diagnostic_summary: {
      unsupported_probe_chunk_lengths: [2, 10],
    } };
    mocks.listCriticDiagnostics.mockResolvedValue({ jobs: [completed] });
    mocks.getCriticDiagnostic.mockResolvedValue(completed);
    render(<ToolsPage />);
    const warning = await screen.findByRole("alert");
    expect(warning.textContent).toContain("2、10 步");
    expect(warning.textContent).toContain("Q 值涉及外推，仅供参考");
  });

  it("cancels only the chosen pending diagnostic", async () => {
    mocks.listCriticDiagnostics.mockResolvedValue({ jobs: [job] });
    render(<ToolsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "取消排队" }));
    await waitFor(() => expect(mocks.stopCriticDiagnostic).toHaveBeenCalledExactlyOnceWith("critic-1"));
    await screen.findByText("已取消");
  });

  it("does not let an older detail request restore a canceled task to queued", async () => {
    let resolveDetail!: (value: CriticDiagnostic) => void;
    mocks.listCriticDiagnostics.mockResolvedValue({ jobs: [job] });
    mocks.getCriticDiagnostic.mockImplementation(() => new Promise<CriticDiagnostic>((resolve) => { resolveDetail = resolve; }));
    render(<ToolsPage />);
    await waitFor(() => expect(mocks.getCriticDiagnostic).toHaveBeenCalledWith(job.id));
    fireEvent.click(screen.getByRole("button", { name: "取消排队" }));
    await screen.findByText("已取消");
    await act(async () => resolveDetail(job));
    expect(screen.getByTestId("job-monitor").getAttribute("data-status")).toBe("CANCELED");
    expect(screen.queryByRole("button", { name: "取消排队" })).toBeNull();
  });

  it("requires confirmation before deleting a completed diagnostic and its artifacts", async () => {
    const completed = { ...job, status: "COMPLETED" as const };
    mocks.listCriticDiagnostics.mockResolvedValue({ jobs: [completed] });
    mocks.getCriticDiagnostic.mockResolvedValue(completed);
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<ToolsPage />);
    const history = screen.getByRole("region", { name: "诊断任务记录" });
    const remove = await within(history).findByRole("button", { name: "删除" });
    fireEvent.click(remove);
    expect(mocks.deleteCriticDiagnostic).not.toHaveBeenCalled();
    confirm.mockReturnValue(true);
    fireEvent.click(remove);
    await waitFor(() => expect(mocks.deleteCriticDiagnostic).toHaveBeenCalledExactlyOnceWith("critic-1"));
    await screen.findByText("暂无诊断记录。");
    expect(screen.queryByTestId("job-monitor")).toBeNull();
  });

  it("offers only models with a Value Flows critic and submits a rollout analysis", async () => {
    const vf = { ...policy, policy_id: "vf", label: "VF model", algorithm: "vf",
      inference: { open_loop_steps: 10, max_open_loop_steps: 50 } };
    mocks.getBootstrap.mockResolvedValue({ ...bootstrap, policy_catalog: [policy, vf] });
    const queued = { ...job, id: "returns-1", kind: "return_distribution" } as ReturnDistribution;
    mocks.startReturnDistribution.mockResolvedValue(queued);
    mocks.getReturnDistribution.mockResolvedValue(queued);
    render(<ToolsPage />);
    fireEvent.click(screen.getByRole("button", { name: "VF 回报分布" }));
    const start = screen.getByRole("button", { name: "开始分析" }) as HTMLButtonElement;
    await waitFor(() => expect(start.disabled).toBe(false));
    const model = within(screen.getByRole("region", { name: "回报分布配置" })).getByLabelText("模型");
    expect([...model.querySelectorAll("option")].map((option) => option.textContent)).toEqual(["VF model"]);
    expect((screen.getByLabelText("每次预测执行步数") as HTMLInputElement).value).toBe("10");
    fireEvent.change(screen.getByLabelText("每个分布采样数"), { target: { value: "8" } });
    expect(start.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("每个分布采样数"), { target: { value: "128" } });
    fireEvent.click(start);
    await waitFor(() => expect(mocks.startReturnDistribution).toHaveBeenCalledWith({
      task_id: "task-a", policy_id: "vf", max_steps: 300, open_loop_steps: 10, seed: 7,
      init_state_index: 0, return_samples: 128,
    }));
    expect(mocks.startCriticDiagnostic).not.toHaveBeenCalled();
  });

  it("explains when no model has a Value Flows critic", async () => {
    mocks.getReturnDefaults.mockResolvedValue({ return_samples: 256, policy_ids: [] });
    render(<ToolsPage />);
    fireEvent.click(screen.getByRole("button", { name: "VF 回报分布" }));
    await screen.findByText(/没有带 Value Flows critic 的已训练模型/);
    expect((screen.getByRole("button", { name: "开始分析" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("replays a finished analysis in step with the rollout video", async () => {
    const data: ReturnData = { schema_version: 1, fps: 20, action_count: 20, edges: [-2, -1, 0], samples: 4,
      reference: { available: false, reason: "该奖励配方需要奖励模型的评价", values: null },
      queries: [0, 10].map((step) => ({ step, chosen: 1, scores: [-1.5, -0.4], mean: [-1.5, -0.5],
        q10: [-1.8, -0.9], median: [-1.5, -0.5], q90: [-1.2, -0.1], histograms: [[4, 0], [1, 3]] })) };
    const finished = { ...job, id: "returns-1", kind: "return_distribution", status: "COMPLETED",
      return_summary: { queries: 2, candidates: 2, discount: 0.99, reward_config: { source: "final" },
        return_bounds: [-100, 0], success: false, chosen_best_mean_fraction: 1, analysis: { return_samples: 4 } },
      artifacts: { "returns.json": "/returns.json", "rollout.mp4": "/rollout.mp4", "returns.mp4": "/returns.mp4" },
    } as ReturnDistribution;
    mocks.listReturnDistributions.mockResolvedValue({ jobs: [finished] });
    mocks.getReturnDistribution.mockResolvedValue(finished);
    mocks.getReturnData.mockResolvedValue(data);
    render(<ToolsPage />);
    fireEvent.click(screen.getByRole("button", { name: "VF 回报分布" }));
    const status = await screen.findByText(/查询/, { selector: ".return-status" });
    expect(status.textContent).toContain("1 / 2");
    expect(mocks.getReturnData).toHaveBeenCalledWith("/returns.json");
    expect(screen.getByText(/未画实际回报/).textContent).toContain("奖励模型的评价");
    expect(screen.getByRole("link", { name: "回报分布视频" }).getAttribute("href")).toBe("/returns.mp4");
    expect(screen.getByText("100%")).toBeTruthy();
    const video = document.querySelector(".return-replay video") as HTMLVideoElement;
    Object.defineProperty(video, "currentTime", { value: 0.6, configurable: true });
    fireEvent.timeUpdate(video);
    expect(status.textContent).toContain("2 / 2");
    expect(status.textContent).toContain("第 10 步");
  });

  it("tests the arm and the cameras separately and shows what each link reported", async () => {
    mocks.checkRobot.mockImplementation(async (part: string) => {
      if (part === "arm") throw new Error("「真机」页正在使用机械臂和相机，请先断开再测试");
      return { part, simulated: false, ok: false, items: [
        { name: "第三视角", level: "error", detail: "没有找到相机 D435；已连接：无" },
        { name: "腕部", level: "ok", detail: "29.9 帧/秒", image: "data:image/jpeg;base64,AA==" },
      ] };
    });
    render(<ToolsPage />);
    fireEvent.click(screen.getByRole("button", { name: "真机测试" }));
    expect(mocks.checkRobot).not.toHaveBeenCalled();
    const arm = screen.getByRole("region", { name: "机械臂连接" });
    const cameras = screen.getByRole("region", { name: "相机通信" });
    fireEvent.click(within(cameras).getByRole("button", { name: "开始测试" }));
    expect((within(arm).getByRole("button", { name: "开始测试" }) as HTMLButtonElement).disabled).toBe(true);
    await within(cameras).findByText(/没有找到相机 D435/);
    expect(within(cameras).getByText("未通过")).toBeTruthy();
    expect(within(cameras).getByRole("img", { name: "腕部画面" })).toBeTruthy();
    expect(within(cameras).queryByRole("img", { name: "第三视角画面" })).toBeNull();
    fireEvent.click(within(arm).getByRole("button", { name: "开始测试" }));
    expect((await within(arm).findByRole("alert")).textContent).toContain("请先断开");
    expect(mocks.checkRobot.mock.calls).toEqual([["cameras"], ["arm"]]);
  });

  it("defines a real-robot task from a prompt and only deletes tasks without recordings", async () => {
    const cube = { task_id: "REAL::cube", label: "方块", prompt: "put the cube away", recordings: 3 };
    const drawer = { task_id: "REAL::open_the_drawer", label: "open the drawer", prompt: "open the drawer", recordings: 0 };
    mocks.listRobotTasks.mockResolvedValue([cube]);
    mocks.createRobotTask.mockRejectedValueOnce(new Error("已有名为「方块」的任务，请换一个名称")).mockResolvedValue([cube, drawer]);
    mocks.deleteRobotTask.mockResolvedValue([cube]);
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(<ToolsPage />);
    fireEvent.click(screen.getByRole("button", { name: "真机任务" }));
    const list = screen.getByRole("region", { name: "真机任务列表" });
    expect((await within(list).findByRole("button", { name: "删除" }) as HTMLButtonElement).disabled).toBe(true);
    const create = screen.getByRole("button", { name: "创建任务" }) as HTMLButtonElement;
    const prompt = screen.getByLabelText("提示词") as HTMLTextAreaElement;
    expect(create.disabled).toBe(true);
    fireEvent.change(prompt, { target: { value: "打开抽屉" } });
    expect(screen.getByText(/建议填写英文提示词/)).toBeTruthy();
    fireEvent.change(prompt, { target: { value: "open the drawer" } });
    expect(screen.queryByText(/建议填写英文提示词/)).toBeNull();
    fireEvent.change(screen.getByLabelText("名称（可选）"), { target: { value: "方块" } });
    fireEvent.click(create);
    expect((await screen.findByRole("alert")).textContent).toContain("已有名为");
    expect(prompt.value).toBe("open the drawer");
    fireEvent.change(screen.getByLabelText("名称（可选）"), { target: { value: "" } });
    fireEvent.click(create);
    await within(list).findByText("REAL::open_the_drawer");
    expect(mocks.createRobotTask).toHaveBeenLastCalledWith("open the drawer", "");
    expect(prompt.value).toBe("");
    const remove = within(list).getAllByRole("button", { name: "删除" })[1];
    fireEvent.click(remove);
    expect(mocks.deleteRobotTask).not.toHaveBeenCalled();
    confirm.mockReturnValue(true);
    fireEvent.click(remove);
    await waitFor(() => expect(within(list).queryByText("REAL::open_the_drawer")).toBeNull());
    expect(mocks.deleteRobotTask).toHaveBeenCalledExactlyOnceWith("REAL::open_the_drawer");
  });

  it("shows why the real-robot task file cannot be read", async () => {
    mocks.listRobotTasks.mockRejectedValue(new Error("真机任务文件无法解析"));
    render(<ToolsPage />);
    fireEvent.click(screen.getByRole("button", { name: "真机任务" }));
    expect((await screen.findByRole("alert")).textContent).toBe("真机任务文件无法解析");
  });
});
