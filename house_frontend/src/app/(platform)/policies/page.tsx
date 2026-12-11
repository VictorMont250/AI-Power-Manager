import PolicyList from "@/components/policies/policy-list";
import PageHeader from "@/components/ui/page-header";

export default function PoliciesPage() {
  return (
    <>
      <PageHeader
        title="Policies"
        subtitle="The policies the backend can run in the simulator."
      />
      <PolicyList />
    </>
  );
}
