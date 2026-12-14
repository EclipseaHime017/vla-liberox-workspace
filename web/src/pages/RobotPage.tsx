import { useCallback, useEffect, useRef, useState } from "react";
import { PolicySelector } from "../features/run-config/PolicySelector";
import { getBootstrap } from "../features/run-control/api";
import { calibrateController, controllerStatusText, getController } from "../features/run-control/controller";
import type { Bootstrap, ControllerStatus } from "../features/run-control/types";
import {
  beginRobotSession, connectRobot, disconnectRobot, finishRobotSession, getRobot, handBackRobot, operateRobot,
  robotStream, startRobotSession, takeOverRobot, type RobotOutcome, type RobotStatus,
} from "../features/robot/api";
import "../styles/robot.css";

const ACTIVE = new Set(["LOADING", "READY", "RUNNING", "STOPPING", "POSTPROCESSING"]);
const OWNER = {
  policy: ["策略控制中", "按空格键或推动 SpaceMouse 立即接管"],
  human: ["人工接管中", "松开 SpaceMouse 时机械臂停住，不会自动交还给策略"],
  hold: ["机械臂未运动", ""],
} as const;
const END: Record<string, string> = {
  success: "已标记成功", failure: "已标记失败", stopped: "已停止", max_steps: "达到步数上限",
  cancelled: "未开始运行", error: "运行出错",
};

export function RobotPage() {
  const [bootstrap, setBootstrap] = useState<Bootstrap | null>(null);
  const [status, setStatus] = useState<RobotStatus | null>(null);
  const [mouse, setMouse] = useState<ControllerStatus | null>(null);
  const [taskId, setTaskId] = useState("");
  const [policyId, setPolicyId] = useState("");
  const [maxSteps, setMaxSteps] = useState(1000);
  const [openLoopSteps, setOpenLoopSteps] = useState(1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [streamVersion, setStreamVersion] = useState(0);

  const session = status?.session ?? null;
  const arm = status?.state;
  const active = Boolean(session && ACTIVE.has(session.status));
  const running = session?.status === "RUNNING";
  const owner = active ? session?.control_owner ?? "hold" : "hold";
  const tasks = bootstrap?.robot_task_catalog ?? [];
  const policies = bootstrap?.policy_catalog ?? [];
  const policy = policies.find((item) => item.policy_id === policyId);
  const maxOpenLoop = policy?.io?.native_action_horizon ?? policy?.inference?.max_open_loop_steps ?? 1;

  const choosePolicy = useCallback((id: string, catalog: Bootstrap["policy_catalog"]) => {
    const next = catalog.find((item) => item.policy_id === id);
    setPolicyId(next?.policy_id ?? "");
    setOpenLoopSteps(next?.inference?.open_loop_steps ?? next?.io?.native_action_horizon ?? 1);
  }, []);

  useEffect(() => {
    let current = true;
    void getBootstrap().then((value) => {
      if (!current) return;
      setBootstrap(value);
      setTaskId(value.robot_task_catalog?.[0]?.task_id ?? "");
      choosePolicy(value.model.policy_id || value.policy_catalog[0]?.policy_id || "", value.policy_catalog);
    }).catch((reason) => { if (current) setError(String(reason)); });
    return () => { current = false; };
  }, [choosePolicy]);

  useEffect(() => {
    let current = true, timer = 0;
    const refresh = async () => {
      try {
        const [robot, controller] = await Promise.all([getRobot(), getController("spacemouse")]);
        if (current) { setStatus(robot); setMouse(controller); }
      } catch (reason) { if (current) setError(String(reason)); }
      finally { if (current) timer = window.setTimeout(() => void refresh(), 300); }
    };
    void refresh();
    return () => { current = false; window.clearTimeout(timer); };
  }, []);

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true); setError("");
    try { await action(); setStatus(await getRobot()); }
    catch (reason) { setError(reason instanceof Error ? reason.message : String(reason)); }
    finally { setBusy(false); }
  };
  // Taking over never waits for another request of the page.
  const takeOver = useRef(() => {});
  takeOver.current = () => { void takeOverRobot().then(setStatus).catch((reason) => setError(String(reason))); };
  useEffect(() => {
    if (!running) return;
    const isSpace = (event: KeyboardEvent) => event.code === "Space" || event.key === " ";
    const down = (event: KeyboardEvent) => {
      if (!isSpace(event)) return;
      // Space would also press a focused button, for example the one that hands control back.
      event.preventDefault();
      if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
      if (!event.repeat) takeOver.current();
    };
    const up = (event: KeyboardEvent) => { if (isSpace(event)) event.preventDefault(); };
    window.addEventListener("keydown", down, true);
    window.addEventListener("keyup", up, true);
    return () => { window.removeEventListener("keydown", down, true); window.removeEventListener("keyup", up, true); };
  }, [running]);

  const finish = (outcome: RobotOutcome) => void run(() => finishRobotSession(outcome));
  const mouseReady = mouse?.state === "READY";
  const ready = Boolean(status?.connected && mouseReady && taskId && policy && !active && !busy && !arm?.fault
    && !arm?.homing && Number.isInteger(maxSteps) && maxSteps >= 1 && maxSteps <= 10000
    && Number.isInteger(openLoopSteps) && openLoopSteps >= 1 && openLoopSteps <= maxOpenLoop);
  const [title, hint] = running ? OWNER[owner]
    : session?.status === "LOADING" ? ["正在加载模型", "机械臂保持不动"]
      : session?.status === "READY" ? ["已就绪", "确认周围安全、急停在手边，再点击「开始运行」"]
        : active ? ["正在保存", "机械臂已停止"]
          : arm?.fault ? ["机械臂已停机", "排除原因后点击「恢复」"]
            : arm?.homing ? ["正在回初始位", "途中可以点击「停止」"] : OWNER.hold;

  return <section className="content-page robot-page">
    {error && <div className="error-banner" role="alert"><span>{error}</span><button onClick={() => setError("")}>关闭</button></div>}
    {status?.simulated && <div className="robot-notice" role="status">模拟硬件：没有连接真实机械臂或相机，录下的轨迹会标为测试，不进入训练数据。</div>}
    <div className="robot-layout">
      <div className="robot-main">
        <div className={`robot-owner ${running ? owner : "hold"}`} role="status" aria-label="当前控制者">
          <strong>{title}</strong><span>{hint}</span>
        </div>
        <div className="surface robot-view">
          {status?.connected
            ? <img key={streamVersion} src={`${robotStream}?v=${streamVersion}`} alt="第三视角与腕部相机画面" />
            : <p>连接机械臂后显示相机画面</p>}
          <div><span>第三视角</span><span>腕部</span></div>
          {status?.camera_error && <p className="robot-camera-error" role="alert">{status.camera_error}</p>}
        </div>
        {session && <dl className="surface robot-metrics">
          <div><dt>已执行</dt><dd>{session.action_count} / {session.max_steps} 步</dd></div>
          <div><dt>其中人工</dt><dd>{session.human_action_count} 步</dd></div>
          <div><dt>策略推理</dt><dd>{session.policy_queries} 次</dd></div>
          <div><dt>结果</dt><dd>{active ? "进行中" : session.error ?? END[session.stopped_reason ?? ""] ?? "—"}</dd></div>
        </dl>}
      </div>
      <aside className="robot-side">
        <section className="panel" aria-label="机械臂">
          <div className="panel-title"><h2>机械臂</h2><span>{!status?.connected ? "未连接" : arm?.fault ? "已停机"
            : arm?.homing ? "正在回初始位" : arm?.enabled ? "运动已使能" : "静止"}</span></div>
          {status?.error && <p className="hint controller-error" role="alert">{status.error}</p>}
          {arm?.fault && <p className="hint controller-error" role="alert">{arm.fault}</p>}
          {arm?.gripper_error && <p className="hint controller-error" role="alert">夹爪：{arm.gripper_error}</p>}
          <div className="robot-buttons">
            {status?.connected
              ? <button disabled={busy || active} onClick={() => void run(disconnectRobot)}>断开</button>
              : <button className="primary" disabled={busy} onClick={() => void run(async () => { await connectRobot(); setStreamVersion((value) => value + 1); })}>{busy ? "连接中…" : "连接"}</button>}
            {arm?.homing
              ? <button className="danger" onClick={() => void run(() => operateRobot("disable"))}>停止</button>
              : <button disabled={!status?.connected || busy || active || Boolean(arm?.fault)}
                onClick={() => { if (window.confirm("机械臂将移动到初始位并张开夹爪。请确认周围安全、急停在手边。")) void run(() => operateRobot("home")); }}>回初始位</button>}
            {arm?.fault && <button disabled={busy || active} onClick={() => void run(() => operateRobot("recover"))}>恢复</button>}
          </div>
        </section>
        <section className="panel" aria-label="接管设备">
          <div className="panel-title"><h2>SpaceMouse</h2><span>{running && mouse?.state === "ARMED" ? (owner === "human" ? "正在控制" : "待命，推动即接管") : controllerStatusText(mouse)}</span></div>
          <div className="robot-buttons">
            <button disabled={busy || active || !mouse?.connected || mouse.state === "CALIBRATING"}
              onClick={() => void run(() => calibrateController("spacemouse"))}>{mouse?.calibrated ? "重新校准" : "校准"}</button>
            {mouse?.state === "CALIBRATING" && <progress aria-label="校准进度" max={1} value={mouse.calibration_progress ?? 0} />}
          </div>
          {mouse?.state === "ERROR" && mouse.error && <p className="hint controller-error" role="alert">{mouse.error}</p>}
        </section>
        <section className="panel" aria-label="采集回合">
          <div className="panel-title"><h2>采集回合</h2><span>{active ? session?.id : ""}</span></div>
          {!active && <div className="robot-form">
            <label>任务<select value={taskId} onChange={(event) => setTaskId(event.target.value)}>
              {!tasks.length && <option value="">没有真机任务</option>}
              {tasks.map((task) => <option key={task.task_id} value={task.task_id}>{task.family_label === task.prompt ? task.prompt : `${task.family_label}：${task.prompt}`}</option>)}
            </select></label>
            <label>模型<PolicySelector policies={policies} value={policyId} disabled={busy} onChange={(id) => choosePolicy(id, policies)} /></label>
            <label>步数上限<input type="number" min={1} max={10000} value={maxSteps} onChange={(event) => setMaxSteps(Number(event.target.value))} /></label>
            <label>每次推理执行步数<input type="number" min={1} max={maxOpenLoop} value={openLoopSteps} onChange={(event) => setOpenLoopSteps(Number(event.target.value))} /></label>
            <button className="primary" disabled={!ready} onClick={() => void run(() => startRobotSession({
              task_id: taskId, policy_id: policyId, max_steps: maxSteps, open_loop_steps: openLoopSteps }))}>准备回合</button>
            {bootstrap && !tasks.length && <p className="hint">请先在「工具」→「真机任务」中新建任务。</p>}
            {status?.connected && !mouseReady && <p className="hint">先校准 SpaceMouse：没有接管设备时不能启动。</p>}
          </div>}
          {session?.status === "LOADING" && <button onClick={() => finish("stopped")} disabled={busy}>取消</button>}
          {session?.status === "READY" && <div className="robot-buttons">
            <button className="primary" disabled={busy} onClick={() => void run(beginRobotSession)}>开始运行</button>
            <button disabled={busy} onClick={() => finish("stopped")}>取消</button>
          </div>}
          {running && <div className="robot-run">
            {owner === "human"
              ? <button className="primary" disabled={busy} onClick={() => void run(handBackRobot)}>交还策略</button>
              : <button className="robot-takeover" onClick={() => takeOver.current()}>接管（空格）</button>}
            <div className="robot-buttons">
              <button disabled={busy || session.action_count < (status?.success_confirm_steps ?? 5)} onClick={() => finish("success")}>成功结束</button>
              <button disabled={busy} onClick={() => finish("failure")}>失败结束</button>
            </div>
            <button className="danger" onClick={() => finish("stopped")}>停止</button>
          </div>}
        </section>
      </aside>
    </div>
  </section>;
}
