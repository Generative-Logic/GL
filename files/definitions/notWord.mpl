(notWord[N,+,i0,i1,n,A,B]) :=
(&
	(sequence[N,+,i0,n,A])
	(&
		(sequence[N,+,i0,n,B])
		(>[i,a]
			(in2[i,a,A])
			(>[b]
				(in2[i,b,B])
				(notGate[i0,i1,a,b])
			)
		)
	)
)