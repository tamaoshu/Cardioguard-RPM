import type { LoginResponse } from "../types";
import { http, setAccessToken } from "./http";

export async function login(email: string, password: string): Promise<LoginResponse> {
  const { data } = await http.post<LoginResponse>("/api/auth/login", { email, password });
  setAccessToken(data.accessToken);
  return data;
}

export async function logout(): Promise<void> {
  try {
    await http.post("/api/auth/logout");
  } finally {
    setAccessToken(null);
  }
}

export async function refreshSession(): Promise<LoginResponse | null> {
  try {
    const { data } = await http.post<LoginResponse>("/api/auth/refresh");
    setAccessToken(data.accessToken);
    return data;
  } catch {
    setAccessToken(null);
    return null;
  }
}
