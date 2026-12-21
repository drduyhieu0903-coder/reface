import * as React from "react";
import * as A from "@radix-ui/react-alert-dialog";
import { buttonVariants } from "@/shared/ui/button";
import { cn } from "@/shared/lib/utils";

export const AlertDialog = A.Root;
export const AlertDialogTrigger = A.Trigger;
export const AlertDialogTitle = A.Title;
export const AlertDialogDescription = A.Description;
export const AlertDialogContent = React.forwardRef<
  React.ElementRef<typeof A.Content>,
  React.ComponentPropsWithoutRef<typeof A.Content>
>(({ className, ...props }, ref) => (
  <A.Portal>
    <A.Overlay className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm" />
    <A.Content
      ref={ref}
      data-ui
      className={cn(
        "dialog-sheet fixed left-1/2 top-1/2 z-50 w-[calc(100%-2rem)] max-w-md -translate-x-1/2 -translate-y-1/2 space-y-4 rounded-xl border border-border bg-card p-6 shadow-md", // taste-skill-ignore: genuine floating destructive-confirmation dialog.
        className,
      )}
      {...props}
    />
  </A.Portal>
));
AlertDialogContent.displayName = "AlertDialogContent";
export const AlertDialogAction = React.forwardRef<
  React.ElementRef<typeof A.Action>,
  React.ComponentPropsWithoutRef<typeof A.Action>
>(({ className, ...props }, ref) => (
  <A.Action
    ref={ref}
    className={cn(buttonVariants({ variant: "destructive" }), className)}
    {...props}
  />
));
AlertDialogAction.displayName = "AlertDialogAction";
export const AlertDialogCancel = React.forwardRef<
  React.ElementRef<typeof A.Cancel>,
  React.ComponentPropsWithoutRef<typeof A.Cancel>
>(({ className, ...props }, ref) => (
  <A.Cancel
    ref={ref}
    className={cn(buttonVariants({ variant: "outline" }), className)}
    {...props}
  />
));
AlertDialogCancel.displayName = "AlertDialogCancel";
