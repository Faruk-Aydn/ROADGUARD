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
  { id: "dashboard", label: "Genel Bakış", path: "/", icon: LayoutDashboard },
  { id: "live-analysis", label: "Canlı Analiz", path: "/live-analysis", icon: Activity },
  { id: "detections", label: "Hasar Tespitleri", path: "/detections", icon: AlertTriangle },
  { id: "map", label: "Hasar Haritası", path: "/map", icon: MapPin },
  { id: "reports", label: "Raporlama", path: "/reports", icon: BarChart3 },
  { id: "system", label: "Model ve Sistem", path: "/system", icon: Cpu },
  {
    id: "users",
    label: "Kullanıcı Yönetimi",
    path: "/users",
    icon: Users,
    allowedRoles: ["ADMIN"],
  },
  {
    id: "settings",
    label: "Ayarlar",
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
