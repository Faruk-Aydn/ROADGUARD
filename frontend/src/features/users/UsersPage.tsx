import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { KeyRound, UserPlus } from "lucide-react";
import { useState, type FormEvent } from "react";

import { ErrorState } from "../../components/feedback/ErrorState";
import { LoadingState } from "../../components/feedback/LoadingState";
import { RoleBadge } from "../../components/ui/Badge";
import { Button } from "../../components/ui/Button";
import { Card, CardDescription, CardHeader, CardTitle } from "../../components/ui/Card";
import { Input } from "../../components/ui/Input";
import { formatDateTime } from "../../lib/format";
import { createUser, listUsers, resetUserPassword, updateUser } from "../../services/apiClient";
import type { UserPublic, UserRole } from "../../types/auth";
import { useAuth } from "../auth/AuthContext";

const MIN_PASSWORD = 10;
const USERS_KEY = ["users"];

function CreateUserCard() {
  const queryClient = useQueryClient();
  const [form, setForm] = useState({ name: "", email: "", password: "", role: "OPERATOR" as UserRole });
  const [localError, setLocalError] = useState<string | null>(null);
  const mutation = useMutation({
    mutationFn: () => createUser(form),
    onSuccess: () => {
      setForm({ name: "", email: "", password: "", role: "OPERATOR" });
      void queryClient.invalidateQueries({ queryKey: USERS_KEY });
    },
  });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    setLocalError(null);
    if (form.password.length < MIN_PASSWORD) {
      setLocalError(`Parola en az ${MIN_PASSWORD} karakter olmalıdır.`);
      return;
    }
    mutation.mutate();
  };

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Yeni Kullanıcı</CardTitle>
          <CardDescription>Saha operatörü veya yönetici hesabı oluşturun</CardDescription>
        </div>
      </CardHeader>
      <form onSubmit={submit} className="grid gap-3 md:grid-cols-2 xl:grid-cols-5 xl:items-end">
        <Input label="Ad Soyad" required minLength={2} value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
        <Input label="E-posta" type="email" required value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} />
        <Input
          label="Geçici parola"
          type="password"
          required
          autoComplete="new-password"
          value={form.password}
          onChange={(e) => setForm({ ...form, password: e.target.value })}
        />
        <div className="space-y-1.5">
          <label htmlFor="new-user-role" className="block text-xs font-semibold text-[var(--rg-text-primary)]">Rol</label>
          <select
            id="new-user-role"
            value={form.role}
            onChange={(e) => setForm({ ...form, role: e.target.value as UserRole })}
            className="block h-10 w-full rounded-lg border border-[var(--rg-border)] bg-white px-3 text-sm"
          >
            <option value="OPERATOR">Saha Operatörü</option>
            <option value="ADMIN">Sistem Yöneticisi</option>
          </select>
        </div>
        <Button type="submit" loading={mutation.isPending} icon={<UserPlus className="h-4 w-4" aria-hidden="true" />}>
          Oluştur
        </Button>
      </form>
      {(localError || mutation.isError) && (
        <p role="alert" className="mt-2 text-xs text-[#DC2626]">{localError ?? mutation.error?.message}</p>
      )}
    </Card>
  );
}

function UserRow({ user, isSelf }: { user: UserPublic; isSelf: boolean }) {
  const queryClient = useQueryClient();
  const [resetOpen, setResetOpen] = useState(false);
  const [password, setPassword] = useState("");
  const refresh = () => void queryClient.invalidateQueries({ queryKey: USERS_KEY });

  const update = useMutation({
    mutationFn: (payload: Parameters<typeof updateUser>[1]) => updateUser(user.id, payload),
    onSuccess: refresh,
  });
  const reset = useMutation({
    mutationFn: () => resetUserPassword(user.id, password),
    onSuccess: () => {
      setPassword("");
      setResetOpen(false);
    },
  });
  const error = update.error ?? reset.error;

  return (
    <tr className="align-top">
      <td className="px-4 py-3">
        <p className="font-semibold text-[var(--rg-text-primary)]">{user.name}{isSelf && " (siz)"}</p>
        <p className="text-xs text-[var(--rg-text-secondary)]">{user.email}</p>
        {error && <p role="alert" className="mt-1 text-xs text-[#DC2626]">{error.message}</p>}
      </td>
      <td className="px-4 py-3"><RoleBadge role={user.role} /></td>
      <td className="px-4 py-3 text-xs">
        <span className={user.is_active ? "font-semibold text-[#16A34A]" : "font-semibold text-[#64748B]"}>
          {user.is_active ? "Aktif" : "Devre dışı"}
        </span>
      </td>
      <td className="px-4 py-3 text-xs text-[var(--rg-text-secondary)]">{formatDateTime(user.created_at)}</td>
      <td className="px-4 py-3">
        <div className="flex flex-wrap justify-end gap-2">
          <Button
            size="sm"
            variant="secondary"
            disabled={isSelf}
            loading={update.isPending}
            onClick={() => update.mutate({ role: user.role === "ADMIN" ? "OPERATOR" : "ADMIN" })}
          >
            {user.role === "ADMIN" ? "Operatör yap" : "Yönetici yap"}
          </Button>
          <Button
            size="sm"
            variant={user.is_active ? "danger" : "secondary"}
            disabled={isSelf}
            onClick={() => update.mutate({ is_active: !user.is_active })}
          >
            {user.is_active ? "Devre dışı bırak" : "Etkinleştir"}
          </Button>
          <Button
            size="sm"
            variant="ghost"
            icon={<KeyRound className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={() => setResetOpen((v) => !v)}
          >
            Parola sıfırla
          </Button>
        </div>
        {resetOpen && (
          <form
            className="mt-2 flex justify-end gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (password.length >= MIN_PASSWORD) reset.mutate();
            }}
          >
            <label htmlFor={`pw-${user.id}`} className="sr-only">Yeni parola</label>
            <input
              id={`pw-${user.id}`}
              type="password"
              autoComplete="new-password"
              placeholder={`Yeni parola (en az ${MIN_PASSWORD})`}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="h-8 w-56 rounded-lg border border-[var(--rg-border)] px-2.5 text-xs"
            />
            <Button type="submit" size="sm" disabled={password.length < MIN_PASSWORD} loading={reset.isPending}>
              Kaydet
            </Button>
          </form>
        )}
      </td>
    </tr>
  );
}

export function UsersPage() {
  const { user: me } = useAuth();
  const usersQuery = useQuery({ queryKey: USERS_KEY, queryFn: listUsers, retry: false });

  return (
    <div className="space-y-6">
      <CreateUserCard />
      <Card padded={false}>
        <div className="p-5 pb-0">
          <CardHeader>
            <div>
              <CardTitle>Kullanıcılar</CardTitle>
              <CardDescription>Devre dışı bırakılan kullanıcıların oturumları hemen geçersiz olur</CardDescription>
            </div>
          </CardHeader>
        </div>
        {usersQuery.isLoading && <div className="p-5"><LoadingState message="Kullanıcılar yükleniyor..." /></div>}
        {usersQuery.isError && (
          <div className="p-5">
            <ErrorState title="Kullanıcılar alınamadı" message={usersQuery.error.message} onRetry={() => void usersQuery.refetch()} />
          </div>
        )}
        {usersQuery.data && (
          <div className="relative overflow-x-auto">
            <table className="w-full min-w-[820px] text-left text-sm">
              <thead className="border-y border-[var(--rg-border)] bg-[var(--rg-bg)] text-xs text-[var(--rg-text-secondary)]">
                <tr>
                  <th scope="col" className="px-4 py-2.5 font-semibold">Kullanıcı</th>
                  <th scope="col" className="px-4 py-2.5 font-semibold">Rol</th>
                  <th scope="col" className="px-4 py-2.5 font-semibold">Durum</th>
                  <th scope="col" className="px-4 py-2.5 font-semibold">Oluşturma</th>
                  <th scope="col" className="px-4 py-2.5"><span className="sr-only">İşlemler</span></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--rg-border)]">
                {usersQuery.data.map((u) => (
                  <UserRow key={u.id} user={u} isSelf={u.id === me?.id} />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
