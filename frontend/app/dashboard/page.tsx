import type { Metadata } from "next";
import { Dashboard } from "@/components/dashboard/Dashboard";

export const metadata: Metadata = { title: "Live system · Pulse Feed" };

export default function DashboardPage() {
  return <Dashboard />;
}
