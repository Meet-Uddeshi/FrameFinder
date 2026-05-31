import * as React from "react"
import { cn } from "../../utils/cn"

export interface ButtonProps
    extends React.ButtonHTMLAttributes<HTMLButtonElement> {
    variant?: "default" | "destructive" | "outline" | "secondary" | "ghost" | "link"
    size?: "default" | "sm" | "lg" | "icon"
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
    ({ className, variant = "default", size = "default", ...props }, ref) => {
        const Comp = "button"

        const baseStyles = "inline-flex items-center justify-center whitespace-nowrap text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50 uppercase tracking-wider relative overflow-hidden group"

        const variants = {
            default: "bg-primary text-primary-foreground hover:bg-primary/90 shadow-[0_0_10px_rgba(245,158,11,0.5)] border border-primary",
            destructive: "bg-destructive text-destructive-foreground hover:bg-destructive/90 border border-destructive/50",
            outline: "border border-input bg-background hover:bg-accent hover:text-accent-foreground hover:border-primary/50",
            secondary: "bg-secondary text-secondary-foreground hover:bg-secondary/80 border border-secondary shadow-[0_0_10px_rgba(45,212,191,0.3)]",
            ghost: "hover:bg-accent hover:text-accent-foreground",
            link: "text-primary underline-offset-4 hover:underline",
        }

        const sizes = {
            default: "h-9 px-4 py-2",
            sm: "h-8 px-3 text-xs",
            lg: "h-10 px-8",
            icon: "h-9 w-9",
        }

        return (
            <Comp
                className={cn(baseStyles, variants[variant], sizes[size], className)}
                ref={ref}
                {...props}
            >
                <span className="relative z-10 flex items-center gap-2">{props.children}</span>
                {variant === 'default' && (
                    <span className="absolute inset-0 bg-white/20 translate-y-full group-hover:translate-y-0 transition-transform duration-300 ease-out z-0" />
                )}
            </Comp>
        )
    }
)
Button.displayName = "Button"

export { Button }