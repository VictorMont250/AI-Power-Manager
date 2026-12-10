import PolicyList from "@/components/policies/policy-list";

export default function PoliciesPage() {
  return (
    <main>
      <h1 className="text-2xl font-bold mb-6">
        All Policies
      </h1>

      <PolicyList />
    </main>
  );
}
