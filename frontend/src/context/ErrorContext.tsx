import { createContext, useContext, useState, type ReactNode } from 'react';

type ErrorSeverity = 'info' | 'warning' | 'error' | 'critical';

interface AppError {
    message: string;
    code?: string;
    severity: ErrorSeverity;
    timestamp: number;
}

interface ErrorContextType {
    error: AppError | null;
    triggerError: (message: string, severity?: ErrorSeverity, code?: string) => void;
    clearError: () => void;
}

const ErrorContext = createContext<ErrorContextType | undefined>(undefined);

export const ErrorProvider = ({ children }: { children: ReactNode }) => {
    const [error, setError] = useState<AppError | null>(null);

    const triggerError = (message: string, severity: ErrorSeverity = 'error', code?: string) => {
        setError({
            message,
            severity,
            code,
            timestamp: Date.now(),
        });

        // Auto clear info/warning after 5s
        if (severity === 'info' || severity === 'warning') {
            setTimeout(() => setError(null), 5000);
        }
    };

    const clearError = () => setError(null);

    return (
        <ErrorContext.Provider value={{ error, triggerError, clearError }}>
            {children}
        </ErrorContext.Provider>
    );
};

export const useError = () => {
    const context = useContext(ErrorContext);
    if (context === undefined) {
        throw new Error('useError must be used within an ErrorProvider');
    }
    return context;
};