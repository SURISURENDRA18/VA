import { redirect } from "next/navigation";

// Signup is disabled: only the seeded admin account can sign in.
export default function SignupPage() {
  redirect("/auth/login");
}
