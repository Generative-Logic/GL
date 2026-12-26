(bsStage[N,+,i0,i1,n,k,q,A,T]) :=
!(>[S]
	(shiftLeft[N,+,i0,n,k,A,S])
	!(muxWord[N,+,i0,i1,n,q,A,S,T])
)