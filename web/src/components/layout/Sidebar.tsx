export type PageId = "collect" | "robot" | "runs" | "dataset" | "models" | "training" | "evaluation" | "tools" | "settings";

const entries: Array<[PageId, string, string]> = [["collect", "控制台", "●"], ["robot", "真机", "⌬"], ["runs", "运行记录", "▤"], ["dataset", "数据集", "◫"], ["models", "模型", "◇"], ["training", "训练", "↗"], ["evaluation", "测试", "◎"], ["tools", "工具", "⌘"], ["settings", "设置", "⚙"]];

export function Sidebar({ page, onPage }: { page: PageId; onPage: (page: PageId) => void }) {
  return <aside className="app-sidebar"><div className="brand-mark"><span>LX</span><strong>LIBERO Studio</strong></div><nav>{entries.map(([id, label, icon]) => <button key={id} className={page === id ? "active" : ""} onClick={() => onPage(id)}><i>{icon}</i>{label}</button>)}</nav><div className="local-label"><span />本机工作区 · v0.8.5</div></aside>;
}
