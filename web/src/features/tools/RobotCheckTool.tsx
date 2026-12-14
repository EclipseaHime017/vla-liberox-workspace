import { useState } from "react";
import { Badge } from "../../components/ui/Badge";
import { checkRobot, type RobotCheck, type RobotPart } from "../robot/api";

const parts: Array<{ part: RobotPart; title: string; description: string }> = [
  { part: "arm", title: "机械臂连接", description: "逐段检查平台、控制服务、机械臂和夹爪。只读取状态，不使能、不移动机械臂。" },
  { part: "cameras", title: "相机通信", description: "同时打开两路相机约 2 秒，检查型号、帧率和画面间隔。图中是策略看到的画面，请核对方向和位置。" },
];
const levels = { ok: ["正常", "green"], warning: ["注意", "orange"], error: ["失败", "red"] } as const;

export function RobotCheckTool() {
  const [running, setRunning] = useState<RobotPart | null>(null);
  const [results, setResults] = useState<Partial<Record<RobotPart, RobotCheck>>>({});
  const [errors, setErrors] = useState<Partial<Record<RobotPart, string>>>({});

  const check = async (part: RobotPart) => {
    setRunning(part);
    setResults((value) => ({ ...value, [part]: undefined }));
    setErrors((value) => ({ ...value, [part]: undefined }));
    try {
      const result = await checkRobot(part);
      setResults((value) => ({ ...value, [part]: result }));
    } catch (reason) {
      setErrors((value) => ({ ...value, [part]: reason instanceof Error ? reason.message : String(reason) }));
    } finally { setRunning(null); }
  };

  return <>{parts.map(({ part, title, description }) => {
    const result = results[part];
    return <section key={part} className="surface tool-results robot-check" aria-label={title}>
      <div className="panel-title"><strong>{title}</strong>{result && <Badge tone={result.ok ? "green" : "red"}>{result.ok ? "通过" : "未通过"}</Badge>}</div>
      <div className="tool-result-body">
        <p className="muted">{description}</p>
        {errors[part] && <div className="error-banner" role="alert"><span>{errors[part]}</span></div>}
        {result?.simulated && <p className="muted" role="status">当前配置为模拟硬件，结果不代表真实设备。</p>}
        {result && <ul className={part === "cameras" ? "views" : undefined}>{result.items.map((item) => <li key={item.name}>
          <Badge tone={levels[item.level][1]}>{levels[item.level][0]}</Badge><strong>{item.name}</strong>
          <p>{item.detail}</p>
          {item.image && <img src={item.image} alt={`${item.name}画面`} />}
        </li>)}</ul>}
        <div><button className="primary" disabled={running !== null} onClick={() => void check(part)}>
          {running === part ? "测试中…" : result || errors[part] ? "重新测试" : "开始测试"}</button></div>
      </div>
    </section>;
  })}</>;
}
