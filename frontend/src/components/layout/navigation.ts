import type { LucideIcon } from "lucide-react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  LayoutDashboard,
  MapPin,
  Settings,
  Users,
  Wrench,
} from "lucide-react";

import type { UserRole } from "../../types/auth";

export interface NavItem {
  id: string;
  label: string;
  path: string;
  icon: LucideIcon;
  allowedRoles?: UserRole[];
}

export const SIDEBAR_NAVIGATION: NavItem[] = [
  { id: "dashboard", label: "Dashboard", path: "/", icon: LayoutDashboard },
  { id: "detections", label: "Yol Hasarları", path: "/detections", icon: AlertTriangle },
  { id: "map", label: "Harita", path: "/map", icon: MapPin },
  { id: "live-analysis", label: "Analizler", path: "/live-analysis", icon: Activity },
  { id: "maintenance", label: "Bakım ve Onarım", path: "/maintenance", icon: Wrench },
  { id: "reports", label: "Raporlar", path: "/reports", icon: BarChart3 },
  { id: "system", label: "Model Yönetimi", path: "/system", icon: Cpu },
  {
    id: "users",
    label: "Kullanıcı Yönetimi",
    path: "/users",
    icon: Users,
    allowedRoles: ["ADMIN"],
  },
  {
    id: "settings",
    label: "Sistem Ayarları",
    path: "/settings",
    icon: Settings,
    allowedRoles: ["ADMIN"],
  },
];

export function getNavigationForRole(role: UserRole): NavItem[] {
  return SIDEBAR_NAVIGATION.filter(
    (item) => !item.allowedRoles || item.allowedRoles.includes(role),
  );
}

export function findNavItemByPath(pathname: string): NavItem | undefined {
  if (pathname === "/") {
    return SIDEBAR_NAVIGATION[0];
  }
  return SIDEBAR_NAVIGATION.find(
    (item) => item.path !== "/" && (pathname === item.path || pathname.startsWith(`${item.path}/`)),
  );
}
