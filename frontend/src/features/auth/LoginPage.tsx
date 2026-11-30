import { useState, type FormEvent } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { Shield } from "lucide-react";

import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { Button } from "../../components/ui/Button";
import { Card } from "../../components/ui/Card";
import { Input } from "../../components/ui/Input";
import { ApiError } from "../../services/apiClient";
import { useAuth } from "./AuthContext";

interface LocationState {
  from?: { pathname?: string };
}

export function LoginPage() {
  const { user, isLoading, sessionError, login, retrySessionCheck } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const redirectTarget = (location.state as LocationState | null)?.from?.pathname || "/";

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<{ code?: string; message: string } | null>(null);

  if (isLoading) {
    return <LoadingState fullScreen message="Oturum durumu doğrulanıyor..." />;
  }

  if (user) {
    return <Navigate to={redirectTarget} replace />;
  }

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setFormError(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !password) {
      setFormError({ message: "Lütfen e-posta adresinizi ve parolanızı girin." });
      return;
    }

    setSubmitting(true);
    try {
      await login(trimmedEmail, password);
      navigate(redirectTarget, { replace: true });
    } catch (err) {
      if (err instanceof ApiError) {
        setFormError({ code: err.code, message: err.message });
      } else {
        setFormError({ message: "Giriş sırasında beklenmeyen bir hata oluştu." });
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col justify-center bg-[var(--rg-bg)] px-4 py-10">
      <div className="mx-auto w-full max-w-md">
        <div className="mb-6 flex flex-col items-center text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-[var(--rg-navy)] text-white shadow-xs">
            <Shield className="h-6 w-6 text-[#60a5fa]" aria-hidden="true" />
          </div>
          <h1 className="mt-4 text-2xl font-bold tracking-tight text-[var(--rg-text-primary)]">
            RoadGuard
          </h1>
          <p className="mt-1 text-sm text-[var(--rg-text-secondary)]">
            Belediye Yol Hasarı Tespit ve Bakım Yönetim Platformu
          </p>
        </div>

        <Card>
          <div className="mb-5 border-b border-[var(--rg-border)] pb-3.5">
            <h2 className="text-base font-semibold text-[var(--rg-text-primary)]">
              Kurumsal Oturum Açma
            </h2>
            <p className="mt-0.5 text-xs text-[var(--rg-text-secondary)]">
              Yetkili personel hesabınızla devam edin.
            </p>
          </div>

          {sessionError && (
            <div className="mb-4">
              <ErrorState
                title="Sunucu Bağlantısı Kontrol Edilemedi"
                code={sessionError.code}
                message={sessionError.message}
                onRetry={retrySessionCheck}
              />
            </div>
          )}

          {formError && (
            <div className="mb-4">
              <ErrorState
                title="Oturum Açılamadı"
                code={formError.code}
                message={formError.message}
              />
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4" noValidate>
            <Input
              label="E-posta Adresi"
              type="email"
              name="email"
              autoComplete="email"
              placeholder="ornek@belediye.gov.tr"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              disabled={submitting}
              required
            />

            <Input
              label="Parola"
              type="password"
              name="password"
              autoComplete="current-password"
              placeholder="Parolanızı girin"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={submitting}
              required
            />

            <Button type="submit" className="w-full" loading={submitting}>
              Giriş Yap
            </Button>
          </form>
        </Card>

        <p className="mt-5 text-center text-xs text-[var(--rg-text-secondary)]">
          Oturumlar güvenli httpOnly çerez ve CSRF doğrulaması ile korunmaktadır.
        </p>
      </div>
    </div>
  );
}
