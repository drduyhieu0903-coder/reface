import * as React from "react";
import * as D from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { cn } from "@/shared/lib/utils";
import { useLocale } from "@/shared/i18n/locale";

export const Dialog = D.Root;
export const DialogTrigger = D.Trigger;
export const DialogClose = D.Close;
export const DialogContent = React.forwardRef<
  React.ElementRef<typeof D.Content>,
  React.ComponentPropsWithoutRef<typeof D.Content>
>(({ className, children, ...props }, ref) => {
  const { t } = useLocale();
  return (
  <D.Portal>
    <D.Overlay className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm" />
    <D.Content
      ref={ref}
      data-ui
      className={cn(
        "dialog-sheet fixed left-1/2 top-1/2 z-50 grid max-h-[90dvh] w-[calc(100%-2rem)] max-w-2xl -translate-x-1/2 -translate-y-1/2 gap-5 overflow-y-auto rounded-xl border border-border bg-card p-6 shadow-md focus:outline-none", // taste-skill-ignore: genuine floating, focus-managed modal dialog.
        className,
      )}
      {...props}
    >
      {children}
      <D.Close className="dialog-close absolute right-4 top-4 inline-flex items-center justify-center rounded-md p-1.5 text-muted-foreground hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <X className="size-4" />
        <span className="sr-only">{t("Close", "Đóng")}</span>
      </D.Close>
    </D.Content>
  </D.Portal>
  );
});
DialogContent.displayName = "DialogContent";
export const DialogTitle = D.Title;
export const DialogDescription = D.Description;
