export type UserRole = "ADMIN" | "OPERATOR";

export interface UserPublic {
  id: number;
  name: string;
  email: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}
