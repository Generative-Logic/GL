(bsStageBy[N,+,*,i0,i1,i2,n,k,q,m,A,T]) :=
(&
	(bsStage[N,+,i0,i1,n,k,q,A,T])
	(&
		(strictOrder[N,+,q,i2])
		(in3[q,k,m,*])
	)
)