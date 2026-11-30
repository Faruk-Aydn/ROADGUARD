import { createContext, useCallback, useContext, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError, getMe, login as apiLogin, logout as apiLogout } from "../../services/apiClient";
import type { UserPublic } from "../../types/auth";

interface AuthContextValue {
  user: UserPublic | null;
  isLoading: boolean;
  isLoggingOut: boolean;
  sessionError: ApiError | null;
  login: (email: string, password: string) => Promise<UserPublic>;
  logout: () => Promise<void>;
  retrySessionCheck: () => void;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);

const AUTH_ME_KEY = ["auth", "me"] as const;

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();

  const meQuery = useQuery<UserPublic | null, ApiError>({
    queryKey: AUTH_ME_KEY,
    queryFn: async () => {
      try {
        return await getMe();
      } catch (err) {
        if (err instanceof ApiError && err.status === 401) {
          return null;
        }
        throw err;
      }
    },
    retry: false,
    staleTime: 60_000,
  });

  const loginMutation = useMutation({
    mutationFn: ({ email, password }: { email: string; password: string }) =>
      apiLogin(email, password),
    onSuccess: (user) => {
      queryClient.setQueryData(AUTH_ME_KEY, user);
    },
  });

  const logoutMutation = useMutation({
    mutationFn: apiLogout,
    onSuccess: () => {
      queryClient.setQueryData(AUTH_ME_KEY, null);
      queryClient.removeQueries({
        predicate: (query) => query.queryKey[0] !== "auth",
      });
    },
  });

  const login = useCallback(
    async (email: string, password: string) => loginMutation.mutateAsync({ email, password }),
    [loginMutation],
  );

  const logout = useCallback(async () => {
    await logoutMutation.mutateAsync();
  }, [logoutMutation]);

  const retrySessionCheck = useCallback(() => {
    void meQuery.refetch();
  }, [meQuery]);

  return (
    <AuthContext.Provider
      value={{
        user: meQuery.data ?? null,
        isLoading: meQuery.isLoading,
        isLoggingOut: logoutMutation.isPending,
        sessionError: meQuery.error ?? null,
        login,
        logout,
        retrySessionCheck,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
