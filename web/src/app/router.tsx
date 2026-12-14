export type AppRoute =
  | "collect"
  | "robot"
  | "runs"
  | "dataset"
  | "training"
  | "evaluation"
  | "tools"
  | "settings";
export const DEFAULT_ROUTE: AppRoute = "collect";
