import { useQuery } from "@tanstack/react-query";
import { LogOut } from "lucide-react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";

import { RoleBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { formatDateTime } from "../../lib/format";
import { getModelInfo, getSystemHealth } from "../../services/apiClient";
import { useAuth } from "../auth/AuthContext";

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap justify-between gap-2 py-2.5 text-sm">
      <dt className="text-[var(--rg-text-secondary)]">{label}</dt>
      <dd className="font-medium text-[var(--rg-text-primary)]">{children}</dd>
    </div>
  );
}

/**
 * Read-only settings overview. Values configured on the server (.env, priority.yaml,
 * model_classes.yaml) are shown as-is; nothing here pretends to be editable when the
 * backend does not support changing it at runtime.
 */
export function SettingsPage() {
  const { user, logout, isLoggingOut } = useAuth();
  const healthQuery = useQuery({ queryKey: ["system", "health"], queryFn: getSystemHealth, retry: false });
  const modelQuery = useQuery({ queryKey: ["system", "model"], queryFn: getModelInfo, retry: false });

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>Profil</CardTitle>
              <CardDescription>Oturum açmış kullanıcı</CardDescription>
            </div>
            {user && <RoleBadge role={user.role} />}
          </CardHeader>
          <dl className="divide-y divide-[var(--rg-border)]">
            <Row label="Ad">{user?.name ?? "—"}</Row>
            <Row label="E-posta">{user?.email ?? "—"}</Row>
            <Row label="Hesap oluşturma">{formatDateTime(user?.created_at)}</Row>
          </dl>
          <div className="mt-4">
            <Button
              variant="secondary"
              size="sm"
              loading={isLoggingOut}
              icon={<LogOut className="h-3.5 w-3.5" aria-hidden="true" />}
              onClick={() => void logout()}
            >
              Oturumu Kapat
            </Button>
          </div>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Sistem Bilgisi</CardTitle>
              <CardDescription>Sunucu yapılandırmasından okunur</CardDescription>
            </div>
          </CardHeader>
          <dl className="divide-y divide-[var(--rg-border)]">
            <Row label="Uygulama sürümü">{healthQuery.data ? `v${healthQuery.data.version}` : "—"}</Row>
            <Row label="Model ağırlığı">{modelQuery.data?.weights_file ?? "—"}</Row>
            <Row label="Varsayılan güven eşiği">{modelQuery.data?.default_confidence_threshold ?? "—"}</Row>
            <Row label="Çıkarım cihazı tercihi">{modelQuery.data?.device_preference ?? "—"}</Row>
            <Row label="Saat dilimi (gösterim)">Europe/Istanbul (veriler UTC saklanır)</Row>
          </dl>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Analiz Ayarları</CardTitle>
            <CardDescription>Bu değerler arayüzden değil, sunucu yapılandırmasından yönetilir</CardDescription>
          </div>
        </CardHeader>
        <ul className="space-y-2 text-sm text-[var(--rg-text-secondary)]">
          <li>
            <strong className="text-[var(--rg-text-primary)]">Güven eşiği:</strong> her analiz başlatılırken{" "}
            <Link to="/live-analysis" className="text-[var(--rg-blue)] hover:underline">Canlı Analiz</Link>{" "}
            ekranında ayrı ayrı seçilir.
          </li>
          <li>
            <strong className="text-[var(--rg-text-primary)]">Öncelik ağırlıkları ve eşikleri:</strong>{" "}
            <code>config/priority.yaml</code> dosyasında tanımlıdır.
          </li>
          <li>
            <strong className="text-[var(--rg-text-primary)]">Yükleme boyutu sınırları ve kanıt deposu:</strong>{" "}
            <code>.env</code> (<code>MAX_*_UPLOAD_MB</code>, <code>STORAGE_ROOT</code>) ile ayarlanır.
          </li>
        </ul>
      </Card>
    </div>
  );
}
