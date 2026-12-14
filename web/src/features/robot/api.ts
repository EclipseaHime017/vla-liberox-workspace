import { api } from "../../api/client";
import type { Session } from "../run-control/types";

export type RobotState = {
  enabled: boolean; homing: boolean; reason: string | null; fault: string | null; gripper: number;
  position?: number[]; gripper_width?: number; gripper_error?: string | null;
};

export type RobotSession = Session & {
  control_owner: "policy" | "human" | "hold" | null;
  human_action_count: number;
  robot: { simulated: boolean; takeovers: number } | null;
};

export type RobotStatus = {
  connected: boolean; error: string | null; camera_error: string | null;
  driver: string | null; simulated: boolean | null;
  limits: Record<string, number | number[]> | null;
  state: RobotState | null; session: RobotSession | null; success_confirm_steps: number;
};

export type RobotSessionRequest = { task_id: string; policy_id: string; max_steps: number; open_loop_steps: number };
export type RobotOutcome = "success" | "failure" | "stopped";
export type RobotPart = "arm" | "cameras";
export type RobotCheck = {
  part: RobotPart; simulated: boolean; ok: boolean;
  items: Array<{ name: string; level: "ok" | "warning" | "error"; detail: string; image?: string }>;
};
export type RobotTask = { task_id: string; label: string; prompt: string; recordings: number };

const root = "/api/robot";
const post = <T = RobotStatus>(path: string, body?: unknown) => api<T>(`${root}${path}`, {
  method: "POST", ...(body === undefined ? {} : { body: JSON.stringify(body) }),
});
export const robotStream = `${root}/stream.mjpeg`;
export const getRobot = () => api<RobotStatus>(root);
export const connectRobot = () => post("/connect");
export const disconnectRobot = () => post("/disconnect");
export const checkRobot = (part: RobotPart) => post<RobotCheck>("/check", { part });
export const listRobotTasks = () => api<RobotTask[]>(`${root}/tasks`);
export const createRobotTask = (prompt: string, label: string) => post<RobotTask[]>("/tasks", { prompt, label });
export const deleteRobotTask = (taskId: string) => api<RobotTask[]>(`${root}/tasks/${encodeURIComponent(taskId)}`, { method: "DELETE" });
export const operateRobot = (operation: "home" | "recover" | "disable") => post("/operate", { operation });
export const startRobotSession = (body: RobotSessionRequest) => post<RobotSession>("/session", body);
export const beginRobotSession = () => post("/session/begin");
export const takeOverRobot = () => post("/session/takeover");
export const handBackRobot = () => post("/session/handback");
export const finishRobotSession = (outcome: RobotOutcome) => post("/session/finish", { outcome });
