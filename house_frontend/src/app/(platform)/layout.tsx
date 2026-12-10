
import Link from "next/link";

export default function PlatformLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <div className="min-h-screen flex">
      <aside className="w-64 border-r p-6">
        <h2 className="text-xl font-bold mb-8">
          Smart House
        </h2>

        <nav>
          <ul className="space-y-4">
            <li>
              <Link href="/">Dashboard</Link>
            </li>
            <li>
              <Link href="/runs">Runs</Link>
            </li>
            <li>
              <Link href="/policies">Policies</Link>
            </li>
            <li>
              <Link href="/demo">Live demo</Link>
            </li>
          </ul>
        </nav>
      </aside>

      <section className="flex-1 p-8">
        {children}
      </section>
    </div>
  );
}
