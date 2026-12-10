import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "DocuMind AI — answers grounded in your documents",
  description: "Upload PDF and TXT documents and ask questions with traceable, server-verified citations.",
};

// themeColor/colorScheme are Next 16 `viewport` fields (see next/dist/docs/.../generate-viewport.md).
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#f7f8fa",
  colorScheme: "light",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full">{children}</body>
    </html>
  );
}
