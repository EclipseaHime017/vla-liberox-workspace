import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { RobotSession, RobotStatus } from "../features/robot/api";
import type { Bootstrap } from "../features/run-control/types";

const mocks = vi.hoisted(() => ({
  getBootstrap: vi.fn(), getController: vi.fn(), calibrateController: vi.fn(),
  getRobot: vi.fn(), connectRobot: vi.fn(), disconnectRobot: vi.fn(), operateRobot: vi.fn(), startRobotSession: vi.fn(),
  beginRobotSession: vi.fn(), takeOverRobot: vi.fn(), handBackRobot: vi.fn(), finishRobotSession: vi.fn(),
}));
vi.mock("../features/run-control/api", () => ({ getBootstrap: mocks.getBootstrap }));
vi.mock("../features/run-control/controller", () => ({
  getController: mocks.getController, calibrateController: mocks.calibrateController, controllerStatusText: () => "控制器已校准",
}));
vi.mock("../features/robot/api", () => ({ ...mocks, robotStream: "/api/robot/stream.mjpeg" }));
import { RobotPage } from "./RobotPage";

const task = { task_id: "REAL::cube", level: "REAL", task_name: "real_cube", family_label: "方块", prompt: "put the cube away" };
const bootstrap = { model: { policy_id: "pi" }, task_catalog: [], robot_task_catalog: [task], policy_catalog: [
  { policy_id: "pi", label: "π₀.₅", io: { native_action_horizon: 10, replay_horizon: 10 }, inference: { open_loop_steps: 5, max_open_loop_steps: 10 } },
] } as unknown as Bootstrap;
const idle: RobotStatus = { connected: true, error: null, camera_error: null, driver: "franka", simulated: false, limits: null,
  state: { enabled: false, homing: false, reason: null, fault: null, gripper: -1 }, session: null, success_confirm_steps: 5 };
const running = (changes: Partial<RobotSession> = {}): RobotStatus => ({ ...idle, session: { id: "run", status: "RUNNING",
  control_owner: "policy", action_count: 12, max_steps: 400, human_action_count: 0, policy_queries: 3, error: null,
  stopped_reason: null, ...changes } as RobotSession });

async function show(status: RobotStatus) {
  mocks.getRobot.mockResolvedValue(status);
  render(<RobotPage />);
  await act(async () => { await Promise.resolve(); });
}

describe("robot page", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.getBootstrap.mockResolvedValue(bootstrap);
    mocks.getController.mockResolvedValue({ state: "READY", connected: true, calibrated: true });
    for (const name of ["connectRobot", "takeOverRobot", "handBackRobot", "finishRobotSession", "beginRobotSession", "startRobotSession", "operateRobot"] as const)
      mocks[name].mockResolvedValue(idle);
  });
  afterEach(() => { cleanup(); vi.restoreAllMocks(); });

  it("prepares an episode only with a connected arm and a calibrated SpaceMouse", async () => {
    mocks.getController.mockResolvedValue({ state: "UNCALIBRATED", connected: true, calibrated: false });
    await show(idle);
    const prepare = screen.getByRole("button", { name: "准备回合" }) as HTMLButtonElement;
    await screen.findByText(/先校准 SpaceMouse/);
    expect(prepare.disabled).toBe(true);
    mocks.getController.mockResolvedValue({ state: "READY", connected: true, calibrated: true });
    await waitFor(() => expect(prepare.disabled).toBe(false), { timeout: 2000 });
    fireEvent.click(prepare);
    await waitFor(() => expect(mocks.startRobotSession).toHaveBeenCalledWith({
      task_id: "REAL::cube", policy_id: "pi", max_steps: 1000, open_loop_steps: 5 }));
    expect(mocks.beginRobotSession).not.toHaveBeenCalled();
  });

  it("starts moving only after a separate confirmation", async () => {
    await show(running({ status: "READY", control_owner: "hold", action_count: 0 }));
    expect(screen.getByRole("status", { name: "当前控制者" }).textContent).toContain("已就绪");
    fireEvent.click(screen.getByRole("button", { name: "开始运行" }));
    await waitFor(() => expect(mocks.beginRobotSession).toHaveBeenCalledOnce());
  });

  it("takes over with the space key without pressing the focused button", async () => {
    await show(running());
    expect(screen.getByRole("status", { name: "当前控制者" }).textContent).toContain("策略控制中");
    const fail = screen.getByRole("button", { name: "失败结束" });
    fail.focus();
    const key = new KeyboardEvent("keydown", { code: "Space", key: " ", bubbles: true, cancelable: true });
    act(() => { fail.dispatchEvent(key); });
    expect(key.defaultPrevented).toBe(true);
    expect(document.activeElement).not.toBe(fail);
    const release = new KeyboardEvent("keyup", { code: "Space", key: " ", bubbles: true, cancelable: true });
    act(() => { fail.dispatchEvent(release); });
    expect(release.defaultPrevented).toBe(true);
    await waitFor(() => expect(mocks.takeOverRobot).toHaveBeenCalledOnce());
    expect(mocks.finishRobotSession).not.toHaveBeenCalled();
  });

  it("returns control to the policy only through its button", async () => {
    await show(running({ control_owner: "human", human_action_count: 4 }));
    expect(screen.getByRole("status", { name: "当前控制者" }).textContent).toContain("人工接管中");
    expect(screen.queryByRole("button", { name: /接管（空格）/ })).toBeNull();
    expect(mocks.handBackRobot).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "交还策略" }));
    await waitFor(() => expect(mocks.handBackRobot).toHaveBeenCalledOnce());
  });

  it("labels the outcome and refuses success for a too short episode", async () => {
    await show(running({ action_count: 3 }));
    expect((screen.getByRole("button", { name: "成功结束" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "失败结束" }));
    await waitFor(() => expect(mocks.finishRobotSession).toHaveBeenCalledWith("failure"));
  });

  it("asks before homing and explains a stopped arm", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    await show(idle);
    fireEvent.click(screen.getByRole("button", { name: "回初始位" }));
    expect(confirm).toHaveBeenCalledOnce();
    expect(mocks.operateRobot).not.toHaveBeenCalled();
    cleanup();
    await show({ ...idle, state: { ...idle.state!, fault: "cartesian_reflex" } });
    expect(screen.getByText("cartesian_reflex")).toBeTruthy();
    expect(screen.getByRole("status", { name: "当前控制者" }).textContent).toContain("机械臂已停机");
    expect((screen.getByRole("button", { name: "回初始位" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "恢复" }));
    await waitFor(() => expect(mocks.operateRobot).toHaveBeenCalledWith("recover"));
  });

  it("stops the arm on its way home", async () => {
    await show({ ...idle, state: { ...idle.state!, homing: true } });
    expect(screen.queryByRole("button", { name: "回初始位" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "停止" }));
    await waitFor(() => expect(mocks.operateRobot).toHaveBeenCalledWith("disable"));
  });

  it("says when the hardware is simulated", async () => {
    await show({ ...idle, simulated: true });
    expect(screen.getByText(/录下的轨迹会标为测试/)).toBeTruthy();
  });
});
