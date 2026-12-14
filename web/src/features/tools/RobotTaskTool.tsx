import { useEffect, useState } from "react";
import { createRobotTask, deleteRobotTask, listRobotTasks, type RobotTask } from "../robot/api";

const message = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);

export function RobotTaskTool() {
  const [tasks, setTasks] = useState<RobotTask[] | null>(null);
  const [prompt, setPrompt] = useState("");
  const [label, setLabel] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    let current = true;
    void listRobotTasks().then((value) => { if (current) setTasks(value); })
      .catch((reason) => { if (current) setLoadError(message(reason)); });
    return () => { current = false; };
  }, []);

  const run = async (action: () => Promise<RobotTask[]>) => {
    setBusy(true); setError("");
    try { setTasks(await action()); return true; }
    catch (reason) { setError(message(reason)); return false; }
    finally { setBusy(false); }
  };
  const create = async () => {
    if (await run(() => createRobotTask(prompt, label))) { setPrompt(""); setLabel(""); }
  };

  return <>
    {error && <div className="error-banner" role="alert"><span>{error}</span><button onClick={() => setError("")}>关闭</button></div>}
    <section className="surface tool-builder" aria-label="新建真机任务">
      <div className="panel-title"><strong>新建真机任务</strong></div>
      <form onSubmit={(event) => { event.preventDefault(); void create(); }}>
        <div className="tool-form robot-task-form">
          <label>提示词<textarea rows={2} maxLength={200} value={prompt} disabled={busy} placeholder="pick up the red cube and place it in the bowl"
            onChange={(event) => setPrompt(event.target.value)} /></label>
          <label>名称（可选）<input maxLength={80} value={label} disabled={busy} placeholder="留空时使用提示词"
            onChange={(event) => setLabel(event.target.value)} /></label>
        </div>
        {/[^\x00-\x7f]/.test(prompt) && <p className="tool-note" role="status">现有策略用英文指令训练，建议填写英文提示词。</p>}
        <div className="tool-actions"><p className="muted">提示词会原样交给策略，并随每条轨迹保存，用于之后的奖励评价和训练。创建后不能修改，需要换说法时另建一个任务。</p>
          <button className="primary" disabled={busy || !prompt.trim()}>创建任务</button></div>
      </form>
    </section>
    <section className="surface tool-history" aria-label="真机任务列表">
      <div className="panel-title"><strong>真机任务</strong>{tasks && <span>{tasks.length} 个</span>}</div>
      {!tasks && loadError ? <div className="tool-result-body"><div className="error-banner" role="alert"><span>{loadError}</span></div></div>
        : !tasks?.length ? <p className="tool-empty muted">{tasks ? "还没有真机任务。" : "读取中…"}</p>
        : <div className="tool-table-scroll"><table><thead><tr><th>名称</th><th>提示词</th><th>记录</th><th>操作</th></tr></thead>
          <tbody>{tasks.map((task) => <tr key={task.task_id}>
            <td><strong>{task.label}</strong><small>{task.task_id}</small></td>
            <td className="robot-task-prompt">{task.prompt}</td><td>{task.recordings} 条</td>
            <td><button className="danger" disabled={busy || task.recordings > 0} title={task.recordings ? "已有记录的任务不能删除" : undefined}
              onClick={() => { if (window.confirm(`删除真机任务「${task.label}」？`)) void run(() => deleteRobotTask(task.task_id)); }}>删除</button></td>
          </tr>)}</tbody></table></div>}
    </section>
  </>;
}
